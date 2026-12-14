import argparse
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as functional
from huggingface_hub import hf_hub_download
from PIL import Image

from .core import ARTIFACTS, REVISION, Encoder, faiss_operation, histogram, normalize, query_view

DATASET = "ashraq/fashion-product-images-small"
DATA_REVISION = "3859c76db2f6f3d3b9a3863345e3ccdbff75879d"


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def rank(gallery, queries):
    return np.argsort(-(queries @ gallery.T), axis=1)


def metrics(ranking, targets):
    positions = np.argmax(ranking == targets[:, None], axis=1) + 1
    return {
        "recall@1": float((positions <= 1).mean()),
        "recall@5": float((positions <= 5).mean()),
        "recall@10": float((positions <= 10).mean()),
        "mrr": float((1 / positions).mean()),
    }


def train_projection(gallery, views, train_ids, seed):
    torch.manual_seed(seed)
    head = torch.nn.Linear(gallery.shape[1], 128, bias=False)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    x, y = torch.from_numpy(gallery[train_ids]), torch.from_numpy(views[train_ids])
    generator = torch.Generator().manual_seed(seed)
    for _ in range(100):
        batch = torch.randperm(len(x), generator=generator)[:64]
        left = functional.normalize(head(x[batch]), dim=-1)
        right = functional.normalize(head(y[batch]), dim=-1)
        logits = left @ right.T / 0.07
        target = torch.arange(len(batch))
        loss = (
            functional.cross_entropy(logits, target) + functional.cross_entropy(logits.T, target)
        ) / 2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return head.weight.detach().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=1200)
    args = parser.parse_args()
    if args.items < 100:
        parser.error("Use at least 100 items for train/validation/test")
    torch.set_num_threads(1)
    (ARTIFACTS / "images").mkdir(parents=True, exist_ok=True)
    file = hf_hub_download(
        DATASET,
        "data/train-00000-of-00002-6cff4c59f91661c3.parquet",
        repo_type="dataset",
        revision=DATA_REVISION,
    )
    # Fixed prefix of one shard is a bounded, reproducible pilot, not the full catalog.
    rows = pq.read_table(file).slice(0, args.items).to_pylist()
    unique = {row["id"]: row for row in rows}
    rows = list(unique.values())
    images, catalog = [], []
    for row in rows:
        image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        filename = f"images/{row['id']}.jpg"
        image.save(ARTIFACTS / filename)
        images.append(image)
        catalog.append(
            {
                "id": int(row["id"]),
                "name": row["productDisplayName"],
                "category": row["articleType"],
                "image": filename,
            }
        )
    order = np.random.default_rng(42).permutation(len(rows))
    cut1, cut2 = int(0.6 * len(rows)), int(0.8 * len(rows))
    train, val, test = order[:cut1], order[cut1:cut2], order[cut2:]
    query_images = [query_view(image, int(row["id"])) for image, row in zip(images, rows)]
    encoder = Encoder()
    gallery, queries = encoder.encode(images), encoder.encode(query_images)
    weight = train_projection(gallery, queries, train, 42)
    np.save(ARTIFACTS / "projection.npy", weight)
    galleries = {
        "color_histogram": np.stack([histogram(im) for im in images]),
        "clip": gallery,
        "clip_metric": normalize(gallery @ weight.T),
    }
    query_vectors = {
        "color_histogram": np.stack([histogram(im) for im in query_images]),
        "clip": queries,
        "clip_metric": normalize(queries @ weight.T),
    }
    np.savez_compressed(
        ARTIFACTS / "evaluation.npz",
        **{f"gallery_{name}": vectors for name, vectors in galleries.items()},
        **{f"queries_{name}": vectors[test] for name, vectors in query_vectors.items()},
        targets=test,
    )
    validation = {
        name: metrics(rank(vectors, query_vectors[name][val]), val)
        for name, vectors in galleries.items()
        if name != "color_histogram"
    }
    selected = max(validation, key=lambda name: validation[name]["recall@1"])
    result = {
        "dataset": DATASET,
        "data_revision": DATA_REVISION,
        "encoder_revision": REVISION,
        "items": len(rows),
        "seed": 42,
        "train": len(train),
        "validation": len(val),
        "test": len(test),
        "selected": selected,
        "validation_models": validation,
        "query_protocol": "Deterministic crop, rotation, brightness and JPEG perturbations",
        "test_models": {
            name: metrics(rank(vectors, query_vectors[name][test]), test)
            for name, vectors in galleries.items()
        },
    }
    selected_rank = rank(galleries[selected], query_vectors[selected][test])
    errors = []
    for offset, target in enumerate(test):
        if selected_rank[offset, 0] != target and len(errors) < 3:
            prediction = int(selected_rank[offset, 0])
            query_images[target].save(ARTIFACTS / f"error-{len(errors)}.jpg")
            errors.append(
                {
                    "expected": catalog[target],
                    "predicted": catalog[prediction],
                    "query_image": f"error-{len(errors)}.jpg",
                    "top10_ids": [catalog[i]["id"] for i in selected_rank[offset, :10]],
                }
            )
    np.save(ARTIFACTS / "index_vectors.npy", galleries[selected].astype("float32"))
    faiss_operation("build", ARTIFACTS)
    save_json(ARTIFACTS / "catalog.json", catalog)
    save_json(ARTIFACTS / "config.json", {"projection": selected == "clip_metric"})
    save_json(
        ARTIFACTS / "split.json",
        {
            key: [catalog[i]["id"] for i in ids]
            for key, ids in [("train", train), ("validation", val), ("test", test)]
        },
    )
    for folder in (ARTIFACTS, Path("reports")):
        save_json(folder / "metrics.json", result)
        save_json(folder / "errors.json", errors)
    for offset, target in enumerate(test[:3]):
        query_images[target].save(ARTIFACTS / f"example-{offset}.jpg")
    print(result)


if __name__ == "__main__":
    main()
