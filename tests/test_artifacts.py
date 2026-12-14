import json

import numpy as np
import pytest

from product_lens.core import ARTIFACTS, faiss_operation


@pytest.mark.skipif(not (ARTIFACTS / "evaluation.npz").exists(), reason="Release not downloaded")
def test_release_faiss_rank_matches_exact_cosine_benchmark():
    config = json.loads((ARTIFACTS / "config.json").read_text())
    name = "clip_metric" if config["projection"] else "clip"
    arrays = np.load(ARTIFACTS / "evaluation.npz")
    gallery, queries = arrays[f"gallery_{name}"], arrays[f"queries_{name}"]
    expected = np.argsort(-(queries[:3] @ gallery.T), axis=1)[:, :10]
    for query, ranking in zip(queries[:3], expected):
        result = faiss_operation("search", ARTIFACTS, {"vector": [query.tolist()], "k": 10})
        assert result["indices"] == ranking.tolist()
