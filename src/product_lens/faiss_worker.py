"""Keep FAISS's OpenMP runtime separate from PyTorch's on macOS."""

import argparse
import json
import sys
from pathlib import Path

import faiss
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["build", "search"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    faiss.omp_set_num_threads(1)
    path = args.directory / "catalog.faiss"
    if args.operation == "build":
        vectors = np.load(args.directory / "index_vectors.npy").astype("float32")
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(path))
    else:
        query = json.load(sys.stdin)
        index = faiss.read_index(str(path))
        vector = np.array(query["vector"], dtype="float32")
        scores, indices = index.search(vector, min(query["k"], index.ntotal))
        print(json.dumps({"scores": scores[0].tolist(), "indices": indices[0].tolist()}))


if __name__ == "__main__":
    main()
