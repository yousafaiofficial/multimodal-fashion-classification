import json
import os
import threading
import uuid
from datetime import datetime, timezone

import numpy as np
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from model_service import FashionVisualEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
GALLERY_DATA_DIR = os.path.join(BASE_DIR, "gallery_data")
INDEX_PATH = os.path.join(GALLERY_DATA_DIR, "index.json")
EMB_PATH = os.path.join(GALLERY_DATA_DIR, "embeddings.npy")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp", "gif"}

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(GALLERY_DATA_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB max upload

engine = FashionVisualEngine(ASSETS_DIR)
store_lock = threading.Lock()


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _load_store():
    if os.path.exists(INDEX_PATH) and os.path.exists(EMB_PATH):
        with open(INDEX_PATH, "r", encoding="utf-8") as f:
            items = json.load(f)
        embeddings = np.load(EMB_PATH)
        if len(items) == 0:
            return [], np.zeros((0, 128), dtype=np.float32)

        keep_indices = [
            i for i, it in enumerate(items)
            if os.path.exists(os.path.join(UPLOAD_DIR, it.get("filename", "")))
        ]
        if len(keep_indices) != len(items):
            items = [items[i] for i in keep_indices]
            embeddings = (
                embeddings[keep_indices]
                if len(keep_indices) > 0
                else np.zeros((0, 128), dtype=np.float32)
            )
            _save_store(items, embeddings)

        return items, embeddings
    return [], np.zeros((0, 128), dtype=np.float32)


def _save_store(items: list, embeddings: np.ndarray):
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)
    np.save(EMB_PATH, embeddings.astype(np.float32))


def _save_uploaded_file(file_storage) -> tuple[str, str]:
    orig_name = secure_filename(file_storage.filename or "image.jpg")
    ext = orig_name.rsplit(".", 1)[1].lower() if "." in orig_name else "jpg"
    item_id = uuid.uuid4().hex[:12]
    saved_name = f"{item_id}.{ext}"
    saved_path = os.path.join(UPLOAD_DIR, saved_name)
    file_storage.save(saved_path)
    return item_id, saved_name


def _compute_matches(query_emb: np.ndarray, items: list, embeddings: np.ndarray, exclude_id: str = None, top_k: int = 8):
    if len(items) == 0 or embeddings.shape[0] == 0:
        return []

    sims = embeddings @ query_emb  # both are L2-normalized -> cosine similarity in [-1, 1]
    order = np.argsort(-sims)
    matches = []
    for idx in order:
        item = items[int(idx)]
        if exclude_id and item["id"] == exclude_id:
            continue
        score = float(sims[int(idx)])
        matches.append({
            **item,
            "similarity": round(max(0.0, min(1.0, score)) * 100.0, 2),
        })
        if len(matches) >= top_k:
            break
    return matches


@app.route("/")
def index():
    return render_template("index.html", classes=engine.classes)


@app.route("/api/health", methods=["GET"])
def health():
    with store_lock:
        items, _ = _load_store()
    return jsonify({
        "status": "ok",
        "classes": engine.classes,
        "gallery_count": len(items),
        "img_size": engine.img_size,
    })


@app.route("/api/gallery", methods=["GET"])
def get_gallery():
    category = request.args.get("category", "").strip()
    with store_lock:
        items, _ = _load_store()
    if category and category.lower() != "all":
        items = [it for it in items if it["predicted_class"].lower() == category.lower()]
    return jsonify({"items": list(reversed(items)), "total": len(items)})


@app.route("/api/gallery/upload", methods=["POST"])
def upload_to_gallery():
    files = request.files.getlist("images")
    if not files:
        single = request.files.get("image")
        if single:
            files = [single]

    if not files or all(f.filename == "" for f in files):
        return jsonify({"error": "No image files provided."}), 400

    title = request.form.get("title", "").strip()
    added_items = []
    new_embs = []

    for f in files:
        if not f or not f.filename or not _allowed_file(f.filename):
            continue
        item_id, saved_name = _save_uploaded_file(f)
        saved_path = os.path.join(UPLOAD_DIR, saved_name)
        try:
            analysis = engine.analyze_image(saved_path, title=title)
        except Exception as exc:
            if os.path.exists(saved_path):
                os.remove(saved_path)
            return jsonify({"error": f"Failed to process {f.filename}: {exc}"}), 400

        item_record = {
            "id": item_id,
            "filename": saved_name,
            "original_name": f.filename,
            "url": f"/static/uploads/{saved_name}",
            "title": title,
            "predicted_class": analysis["predicted_class"],
            "confidence": analysis["confidence"],
            "top3": analysis["top3"],
            "model_used": analysis["model_used"],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        added_items.append(item_record)
        new_embs.append(analysis["embedding"])

    if not added_items:
        return jsonify({"error": "No valid image files found (supported: png, jpg, jpeg, webp, bmp, gif)."}), 400

    with store_lock:
        items, embeddings = _load_store()
        items.extend(added_items)
        new_emb_mat = np.vstack(new_embs).astype(np.float32)
        embeddings = np.vstack([embeddings, new_emb_mat]) if len(embeddings) > 0 else new_emb_mat
        _save_store(items, embeddings)

    return jsonify({"added": added_items, "total": len(items)}), 201


@app.route("/api/match", methods=["POST"])
def find_visual_matches():
    top_k = int(request.form.get("top_k", 8)) if request.form else 8
    gallery_id = request.form.get("gallery_id", "").strip()
    title = request.form.get("title", "").strip()
    save_to_gallery = request.form.get("save_to_gallery", "false").lower() == "true"

    # Case 1: Match using an existing gallery item
    if gallery_id:
        with store_lock:
            items, embeddings = _load_store()
            match_idx = next((i for i, it in enumerate(items) if it["id"] == gallery_id), None)
            if match_idx is None:
                return jsonify({"error": "Gallery item not found."}), 404
            query_item = items[match_idx]
            query_emb = embeddings[match_idx]
            matches = _compute_matches(query_emb, items, embeddings, exclude_id=gallery_id, top_k=top_k)

        return jsonify({"query": query_item, "matches": matches})

    # Case 2: Match using a newly uploaded query image
    file = request.files.get("image")
    if not file or not file.filename or not _allowed_file(file.filename):
        return jsonify({"error": "Please upload a valid image file."}), 400

    item_id, saved_name = _save_uploaded_file(file)
    saved_path = os.path.join(UPLOAD_DIR, saved_name)

    try:
        analysis = engine.analyze_image(saved_path, title=title)
    except Exception as exc:
        if os.path.exists(saved_path):
            os.remove(saved_path)
        return jsonify({"error": f"Could not analyze image: {exc}"}), 400

    query_record = {
        "id": item_id,
        "filename": saved_name,
        "original_name": file.filename,
        "url": f"/static/uploads/{saved_name}",
        "title": title,
        "predicted_class": analysis["predicted_class"],
        "confidence": analysis["confidence"],
        "top3": analysis["top3"],
        "model_used": analysis["model_used"],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    with store_lock:
        items, embeddings = _load_store()
        matches = _compute_matches(analysis["embedding"], items, embeddings, top_k=top_k)

        if save_to_gallery:
            items.append(query_record)
            emb_row = analysis["embedding"].reshape(1, -1).astype(np.float32)
            embeddings = np.vstack([embeddings, emb_row]) if len(embeddings) > 0 else emb_row
            _save_store(items, embeddings)

    return jsonify({
        "query": query_record,
        "matches": matches,
        "saved_to_gallery": save_to_gallery,
    })


@app.route("/api/gallery/<item_id>", methods=["DELETE"])
def delete_gallery_item(item_id: str):
    with store_lock:
        items, embeddings = _load_store()
        idx = next((i for i, it in enumerate(items) if it["id"] == item_id), None)
        if idx is None:
            return jsonify({"error": "Item not found."}), 404

        removed = items.pop(idx)
        embeddings = np.delete(embeddings, idx, axis=0) if len(items) > 0 else np.zeros((0, 128), dtype=np.float32)
        _save_store(items, embeddings)

    file_path = os.path.join(UPLOAD_DIR, removed["filename"])
    if os.path.exists(file_path):
        os.remove(file_path)

    return jsonify({"deleted": item_id, "total": len(items)})


@app.route("/api/gallery/clear", methods=["POST"])
def clear_gallery():
    with store_lock:
        items, _ = _load_store()
        for it in items:
            p = os.path.join(UPLOAD_DIR, it["filename"])
            if os.path.exists(p):
                os.remove(p)
        _save_store([], np.zeros((0, 128), dtype=np.float32))
    return jsonify({"total": 0})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
