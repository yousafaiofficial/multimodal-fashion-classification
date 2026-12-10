"""Download a balanced sample of images from ashraq/fashion-product-images-small
and index them into the Flask Visual Match Gallery."""

import json
import os
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone

import numpy as np

from model_service import FashionVisualEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
GALLERY_DATA_DIR = os.path.join(BASE_DIR, "gallery_data")
INDEX_PATH = os.path.join(GALLERY_DATA_DIR, "index.json")
EMB_PATH = os.path.join(GALLERY_DATA_DIR, "embeddings.npy")

CLASSES = [
    "Topwear",
    "Bottomwear",
    "Dress",
    "Footwear",
    "Bags",
    "Watches",
    "Jewellery",
    "Eyewear",
    "Belts",
    "Headwear",
    "Other",
]


def map_fashion(master: str, sub: str):
    if master == "Footwear":
        return "Footwear"
    return {
        "Topwear": "Topwear",
        "Bottomwear": "Bottomwear",
        "Dress": "Dress",
        "Bags": "Bags",
        "Watches": "Watches",
        "Jewellery": "Jewellery",
        "Eyewear": "Eyewear",
        "Belts": "Belts",
        "Headwear": "Headwear",
    }.get(sub, "Other")


def fetch_rows(offset: int, length: int = 100) -> list:
    url = (
        "https://datasets-server.huggingface.co/rows"
        f"?dataset={urllib.parse.quote('ashraq/fashion-product-images-small')}"
        f"&config=default&split=train&offset={offset}&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "FashionGallerySeeder/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8")).get("rows", [])


def download_image(url: str, dest_path: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "FashionGallerySeeder/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        with open(dest_path, "wb") as f:
            f.write(resp.read())


def seed_gallery(per_class: int = 6, max_pages: int = 40):
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(GALLERY_DATA_DIR, exist_ok=True)

    engine = FashionVisualEngine(ASSETS_DIR)
    counts = {c: 0 for c in CLASSES}
    items = []
    embeddings = []

    print(f"Fetching up to {per_class} images per class ({per_class * len(CLASSES)} total)...")
    for page in range(max_pages):
        if all(v >= per_class for v in counts.values()):
            break

        offset = page * 100
        try:
            rows = fetch_rows(offset, 100)
        except Exception as exc:
            print(f"Skipping offset {offset}: {exc}")
            continue
        if not rows:
            break

        for entry in rows:
            row = entry.get("row", {})
            cls = map_fashion(row.get("masterCategory", ""), row.get("subCategory", ""))
            if not cls or counts[cls] >= per_class:
                continue

            img_info = row.get("image") or {}
            img_url = img_info.get("src")
            if not img_url:
                continue

            item_id = uuid.uuid4().hex[:12]
            filename = f"ds_{cls.lower()}_{item_id}.jpg"
            dest_path = os.path.join(UPLOAD_DIR, filename)
            title = str(row.get("productDisplayName") or cls).strip()

            try:
                download_image(img_url, dest_path)
                analysis = engine.analyze_image(dest_path, title=title)
            except Exception as exc:
                if os.path.exists(dest_path):
                    os.remove(dest_path)
                continue

            counts[cls] += 1
            items.append(
                {
                    "id": item_id,
                    "filename": filename,
                    "original_name": f"{title}.jpg",
                    "url": f"/static/uploads/{filename}",
                    "title": title,
                    "true_category": cls,
                    "predicted_class": analysis["predicted_class"],
                    "confidence": analysis["confidence"],
                    "top3": analysis["top3"],
                    "model_used": analysis["model_used"],
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            embeddings.append(analysis["embedding"])

        print(f"Page {page + 1}: counts = {counts}")

    if not items:
        raise RuntimeError("No images were downloaded from HuggingFace.")

    emb_matrix = np.vstack(embeddings).astype(np.float32)
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)
    np.save(EMB_PATH, emb_matrix)
    print(f"Done! Saved {len(items)} dataset images to {INDEX_PATH}.")


if __name__ == "__main__":
    seed_gallery(per_class=6, max_pages=40)
