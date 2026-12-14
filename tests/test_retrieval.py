import base64
import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from product_lens.api import app
from product_lens.core import normalize, query_view
from product_lens.train import metrics, rank


def test_exact_matches_and_recall():
    gallery = normalize(np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype="float32"))
    result = metrics(rank(gallery, gallery[[2, 0]]), np.array([2, 0]))
    assert result["recall@1"] == 1
    assert result["mrr"] == 1
    np.testing.assert_array_equal(normalize(np.zeros((1, 2))), [[0, 0]])


def test_query_view_reproducible():
    image = Image.new("RGB", (80, 60), "red")
    assert query_view(image, 42).tobytes() == query_view(image, 42).tobytes()


def test_api_rejects_bad_image_and_invalid_k(monkeypatch):
    import product_lens.api as api

    client = TestClient(app)
    assert client.post("/search", json={"image_base64": "abcd"}).status_code == 422
    assert client.post("/search", json={"image_base64": "!!!!"}).status_code == 422
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    assert client.post("/search", json={"image_base64": encoded, "k": 11}).status_code == 422

    class StubSearch:
        def search(self, image, k):
            assert image.size == (16, 16)
            return [{"id": 42, "score": 0.9}][:k]

    monkeypatch.setattr(api, "get_search", StubSearch)
    response = client.post("/search", json={"image_base64": encoded, "k": 1})
    assert response.status_code == 200
    assert response.json()["results"][0]["id"] == 42


def test_faiss_index_uses_isolated_worker(tmp_path):
    from product_lens.core import faiss_operation

    np.save(tmp_path / "index_vectors.npy", np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32"))
    faiss_operation("build", tmp_path)
    result = faiss_operation("search", tmp_path, {"vector": [[0.0, 1.0]], "k": 10})
    assert result["indices"] == [1, 0]
    assert result["scores"] == [1.0, 0.0]
