# Multimodal Fashion Product Classification & Visual Match Gallery

An end-to-end deep learning project for **multimodal fashion product classification** (image + product title) and **visual similarity retrieval**, deployed as an interactive **Flask** web application.

---

## Overview

Fashion e-commerce catalogs combine product photographs with short text titles. This project trains and compares three neural architectures across **11 fashion categories** (`Topwear`, `Bottomwear`, `Dress`, `Footwear`, `Bags`, `Watches`, `Jewellery`, `Eyewear`, `Belts`, `Headwear`, `Other`):

1. **Model A — Image CNN (`model_A_image_seed*.keras`)**: 4-stage convolutional network (`32 → 64 → 128 → 128`) with BatchNorm, ReLU, Global Average Pooling, and a 128-d visual embedding head.
2. **Model B — Text BiLSTM (`model_B_text_seed*.keras`)**: Token embedding (`64-d`) + Bidirectional LSTM (`48` units per direction) with cue-token masking and token dropout regularization.
3. **Model C — Multimodal Fusion (`model_C_fusion_seed*.keras`)**: Combines the 128-d visual branch and 64-d text branch with modality dropout and temperature-calibrated logits.

---

## Repository Structure

```text
├── ANN_DL_Project_Multimodal .ipynb       # Initial prototype notebook (v1)
├── ANN_DL_Project_Multimodal_v2.ipynb     # Intermediate experiments (v2)
├── ANN_DL_Project_Multimodal_v3 .ipynb    # Final training, ablation & calibration notebook (v3)
├── Multimodal_Fashion_Project_Report.pdf  # Project report
└── deploy/                                # Flask Visual Match Gallery web application
    ├── app.py                             # Flask server & REST API
    ├── model_service.py                   # Keras model loader, 128-d embedding & inference engine
    ├── seed_gallery.py                    # Dataset gallery seeder (HuggingFace Datasets API)
    ├── requirements.txt                   # Python dependencies
    ├── assets/                            # Trained .keras weights, metadata, and evaluation plots
    ├── templates/
    │   └── index.html                     # Web gallery & visual search UI
    ├── static/
    │   ├── style.css                      # Responsive dark theme styling
    │   ├── app.js                         # Interactive upload, category filter & match rendering
    │   └── uploads/                       # Indexed gallery images
    ├── gallery_data/                      # Persistent gallery index (index.json & embeddings.npy)
    └── test_images/                       # 55 presentation test images (5 per category across 11 folders)
```

---

## Web Application Features

- **Visual Similarity Search**: Extracts L2-normalized 128-d CNN embeddings from uploaded query images (or any gallery item) and ranks closest visual matches via cosine similarity.
- **Image-Only & Multimodal Inference**: Uses **Model A (Image CNN)** for image-only uploads and automatically switches to **Model C (Multimodal Fusion)** when an optional product title is provided.
- **Temperature-Calibrated Predictions**: Applies fitted temperature scaling (`T_A`, `T_C`) from `flask_deployment_metadata.pkl`.
- **Interactive 11-Class Gallery**: Filter by category (`Topwear` through `Other`), batch-upload random images, or delete items—with automatic synchronization against `static/uploads/`.

---

## Quickstart (Run Locally)

1. **Navigate to the deployment directory and install dependencies:**
   ```bash
   cd deploy
   pip install -r requirements.txt
   ```

2. **(Optional) Re-seed the gallery from HuggingFace (`ashraq/fashion-product-images-small`):**
   ```bash
   python seed_gallery.py
   ```

3. **Start the Flask server:**
   ```bash
   python app.py
   ```

4. **Open in your browser:**
   ```text
   http://127.0.0.1:5000
   ```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Render the Visual Match Gallery UI |
| `GET` | `/api/health` | Service status, supported classes, and gallery count |
| `GET` | `/api/gallery` | List indexed gallery items (supports `?category=<name>`) |
| `POST` | `/api/gallery/upload` | Upload one or more images to classify and index |
| `POST` | `/api/match` | Find top visual matches for an uploaded image or `gallery_id` |
| `DELETE` | `/api/gallery/<id>` | Remove an item from the gallery |
| `POST` | `/api/gallery/clear` | Clear all gallery items |
