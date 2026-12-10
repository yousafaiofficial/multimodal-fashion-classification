import json
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import pickle
import zipfile
import numpy as np
from PIL import Image
import tensorflow as tf
import keras
from keras import layers


# Custom layers matching the training notebook (inference-only behavior)
class RandomGrayscale(layers.Layer):
    def __init__(self, rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.rate = rate

    def call(self, x, training=None):
        return x

    def get_config(self):
        return {**super().get_config(), "rate": self.rate}


class TextAugment(layers.Layer):
    def __init__(self, vocab_size, p_cue=0.5, p_token=0.1, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.p_cue = p_cue
        self.p_token = p_token

    def build(self, input_shape):
        self.cue = self.add_weight(
            name="cue", shape=(self.vocab_size,), initializer="zeros", trainable=False
        )

    def call(self, ids, training=None):
        return ids

    def get_config(self):
        return {
            **super().get_config(),
            "vocab_size": self.vocab_size,
            "p_cue": self.p_cue,
            "p_token": self.p_token,
        }


def _build_image_branch(img_size: int, photometric: bool = True) -> keras.Sequential:
    stages = [(32, 1), (64, 2), (128, 2), (128, 1)]
    l2 = keras.regularizers.l2(1e-4)
    seq = [
        keras.Input(shape=(img_size, img_size, 3)),
        layers.Rescaling(1.0 / 255.0),
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(height_factor=(-0.25, 0.10)),
        layers.RandomTranslation(0.10, 0.10),
    ]
    if photometric:
        seq += [
            layers.RandomBrightness(0.2, value_range=(0.0, 1.0)),
            layers.RandomContrast(0.2, value_range=(0.0, 1.0)),
            RandomGrayscale(0.2),
        ]
    for s, (filters, convs) in enumerate(stages, 1):
        for k in range(convs):
            seq += [
                layers.Conv2D(
                    filters, 3, padding="same", kernel_regularizer=l2, name=f"conv{s}_{k + 1}"
                ),
                layers.BatchNormalization(momentum=0.9),
                layers.ReLU(),
            ]
        if s < len(stages):
            seq.append(layers.MaxPooling2D(2))
    seq += [
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu", kernel_regularizer=l2),
    ]
    return keras.Sequential(seq, name="image_branch")


def _build_text_branch(vocab_capacity: int, max_len: int) -> keras.Sequential:
    l2 = keras.regularizers.l2(1e-4)
    return keras.Sequential(
        [
            keras.Input(shape=(max_len,), dtype="int32"),
            TextAugment(vocab_capacity, 0.5, 0.1, name="text_augment"),
            layers.Embedding(vocab_capacity, 64),
            layers.SpatialDropout1D(0.2),
            layers.Bidirectional(layers.LSTM(48)),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu", kernel_regularizer=l2),
        ],
        name="text_branch",
    )


def _softmax_with_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits / max(float(temperature), 1e-6)
    scaled = scaled - np.max(scaled)
    exp_vals = np.exp(scaled)
    return exp_vals / np.sum(exp_vals)


def _get_keras_output_units(keras_path: str, fallback: int) -> int:
    try:
        with zipfile.ZipFile(keras_path, "r") as z:
            cfg = json.loads(z.read("config.json"))
        units = cfg["config"]["layers"][-1]["config"].get("units")
        if isinstance(units, int) and units > 0:
            return units
    except Exception:
        pass
    return fallback


class FashionVisualEngine:
    """Loads the trained fashion CNN & multimodal fusion models for embedding + classification."""

    def __init__(self, assets_dir: str):
        meta_path = os.path.join(assets_dir, "flask_deployment_metadata.pkl")
        with open(meta_path, "rb") as f:
            self.meta = pickle.load(f)

        self.classes = list(self.meta["classes"])
        self.n_classes = len(self.classes)
        self.img_size = int(self.meta["img_size"])
        self.max_len = int(self.meta["max_len"])
        self.vocab = list(self.meta["vocab"])
        self.temps = self.meta.get("fitted_temperatures_seed42", {"A": 1.0, "C": 1.0})

        model_a_path = os.path.join(assets_dir, "model_A_image_seed42.keras")
        model_c_path = os.path.join(assets_dir, "model_C_fusion_seed42.keras")
        self.model_a_units = _get_keras_output_units(model_a_path, self.n_classes)
        self.model_c_units = _get_keras_output_units(model_c_path, self.n_classes)

        # Model A: Image CNN (primary visual embedding & image-only classifier)
        inp_a = keras.Input(shape=(self.img_size, self.img_size, 3))
        img_branch_a = _build_image_branch(self.img_size, photometric=True)
        x_a = layers.Dropout(0.3)(img_branch_a(inp_a))
        out_a = layers.Dense(self.model_a_units, name="logits")(x_a)
        self.model_a = keras.Model(inp_a, out_a, name="A_image_CNN")
        self.model_a.load_weights(model_a_path)

        # Embedding extractor from Model A's image_branch (128-d feature vector)
        self.embed_model = keras.Model(
            inputs=img_branch_a.inputs,
            outputs=img_branch_a.outputs,
            name="image_embedding_extractor",
        )

        # Model C: Multimodal Fusion (used when user supplies an optional product title)
        vocab_capacity = 8000
        l2 = keras.regularizers.l2(1e-4)
        i_in = keras.Input(shape=(self.img_size, self.img_size, 3), name="image")
        t_in = keras.Input(shape=(self.max_len,), dtype="int32", name="text")
        img_branch_c = _build_image_branch(self.img_size, photometric=True)
        txt_branch_c = _build_text_branch(vocab_capacity, self.max_len)
        fi, ft = img_branch_c(i_in), txt_branch_c(t_in)
        fused = layers.Dense(self.model_c_units, name="fused")(
            layers.Dropout(0.4, name="fusion_dropout")(
                layers.Dense(128, activation="relu", kernel_regularizer=l2, name="fusion_dense")(
                    layers.Concatenate()([fi, ft])
                )
            )
        )
        self.model_c = keras.Model([i_in, t_in], fused, name="C_fusion_full")
        self.model_c.load_weights(model_c_path)

        self.text_vectorizer = layers.TextVectorization(
            max_tokens=vocab_capacity,
            output_sequence_length=self.max_len,
            vocabulary=self.vocab,
        )

    def preprocess_image(self, image_path: str) -> np.ndarray:
        with Image.open(image_path) as img:
            rgb = img.convert("RGB").resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32)
        return np.expand_dims(arr, axis=0)

    def analyze_image(self, image_path: str, title: str = "") -> dict:
        img_batch = self.preprocess_image(image_path)

        # 128-d L2-normalized visual embedding
        raw_emb = self.embed_model(img_batch, training=False).numpy()[0]
        norm = np.linalg.norm(raw_emb)
        emb = (raw_emb / norm) if norm > 1e-8 else raw_emb

        # Image-only prediction (Model A)
        logits_a = self.model_a(img_batch, training=False).numpy()[0]
        probs = _softmax_with_temperature(logits_a, self.temps.get("A", 1.0))
        model_used = "Model A (Image CNN)"

        # If title is provided, use Multimodal Fusion (Model C)
        clean_title = (title or "").strip()
        if clean_title:
            token_ids = self.text_vectorizer(tf.constant([clean_title])).numpy().astype(np.int32)
            logits_c = self.model_c([img_batch, token_ids], training=False).numpy()[0]
            probs = _softmax_with_temperature(logits_c, self.temps.get("C", 1.0))
            model_used = "Model C (Multimodal Fusion)"

        if len(probs) < self.n_classes:
            # 10-class weights paired with 11-class metadata ('Other'):
            # surface 'Other' when max confidence is below 0.45
            max_p = float(np.max(probs))
            other_p = max(0.0, 1.0 - max_p) if max_p < 0.45 else 0.0
            if other_p > 0.0:
                probs = np.concatenate([probs * (1.0 - other_p), np.array([other_p], dtype=np.float32)])
                probs = probs / np.sum(probs)
            else:
                pad = np.zeros(self.n_classes - len(probs), dtype=np.float32)
                probs = np.concatenate([probs, pad])

        top_indices = np.argsort(-probs)[:3]
        top3 = [
            {"category": self.classes[int(idx)], "confidence": round(float(probs[idx]) * 100.0, 2)}
            for idx in top_indices
        ]

        return {
            "embedding": emb.astype(np.float32),
            "predicted_class": top3[0]["category"],
            "confidence": top3[0]["confidence"],
            "top3": top3,
            "model_used": model_used,
        }
