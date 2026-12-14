"""CLIP embeddings, an optional contrastive head, and FAISS cosine retrieval."""

import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from transformers import CLIPModel, CLIPProcessor

MODEL = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
ARTIFACTS = Path("artifacts")


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def normalize(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def query_view(image, seed):
    """Deterministic simulated phone-like disturbance, not real multi-view photos."""
    rng = np.random.default_rng(seed)
    width, height = image.size
    margin = float(rng.uniform(0.04, 0.16))
    image = image.crop(
        (
            int(width * margin),
            int(height * margin),
            int(width * (1 - margin)),
            int(height * (1 - margin)),
        )
    )
    image = image.rotate(float(rng.uniform(-15, 15)), fillcolor="white")
    image = ImageEnhance.Brightness(image).enhance(float(rng.uniform(0.6, 1.3)))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=45)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def histogram(image):
    pixels = np.asarray(image.resize((64, 64)).convert("RGB")).reshape(-1, 3)
    values, _ = np.histogramdd(pixels, bins=(8, 8, 8), range=((0, 256),) * 3)
    return normalize(values.reshape(1, -1).astype("float32"))[0]


class Encoder:
    def __init__(self):
        self.device = device()
        self.processor = CLIPProcessor.from_pretrained(MODEL, revision=REVISION)
        self.model = CLIPModel.from_pretrained(MODEL, revision=REVISION).to(self.device).eval()

    @torch.inference_mode()
    def encode(self, images):
        vectors = []
        for start in range(0, len(images), 32):
            inputs = self.processor(images=images[start : start + 32], return_tensors="pt").to(
                self.device
            )
            vectors.append(self.model.get_image_features(**inputs).cpu().numpy())
        return normalize(np.concatenate(vectors)).astype("float32")


class Search:
    def __init__(self, path=ARTIFACTS):
        self.path = path
        self.catalog = json.loads((path / "catalog.json").read_text())
        self.config = json.loads((path / "config.json").read_text())
        self.encoder = Encoder()
        if not (path / "catalog.faiss").exists():
            raise FileNotFoundError("Catalog index is missing")
        self.weight = np.load(path / "projection.npy") if self.config["projection"] else None

    def search(self, image, k=10):
        image = ImageOps.exif_transpose(image).convert("RGB")
        vector = self.encoder.encode([image])
        if self.weight is not None:
            vector = normalize(vector @ self.weight.T).astype("float32")
        result = faiss_operation("search", self.path, {"vector": vector.tolist(), "k": k})
        scores, indices = result["scores"], result["indices"]
        return [
            dict(self.catalog[i], score=round(float(score), 5))
            for i, score in zip(indices, scores)
            if i >= 0
        ]


def faiss_operation(operation, directory, query=None):
    process = subprocess.run(
        [sys.executable, "-m", "product_lens.faiss_worker", operation, str(directory)],
        input=json.dumps(query),
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    return json.loads(process.stdout) if operation == "search" else None
