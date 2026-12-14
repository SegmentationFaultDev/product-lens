"""Repeat exact retrieval metrics from the exported benchmark features."""

import json

import numpy as np

from .core import ARTIFACTS
from .train import metrics, rank


def main():
    arrays = np.load(ARTIFACTS / "evaluation.npz")
    result = {
        name: metrics(rank(arrays[f"gallery_{name}"], arrays[f"queries_{name}"]), arrays["targets"])
        for name in ("color_histogram", "clip", "clip_metric")
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
