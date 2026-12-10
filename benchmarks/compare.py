"""Compare PCA, a feature autoencoder and optional precomputed music embeddings."""
import argparse
import csv
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from src.config import CHROMA_BINS
from src.feature_extraction import extract_audio_features

LICENSES = {"CC0-1.0", "CC-BY-4.0", "CC-BY-3.0"}
REQUIRED = {"id", "audio", "artist", "genre", "split", "license", "source", "attribution"}


def load_manifest(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows or not all(REQUIRED <= row.keys() for row in rows):
        raise ValueError(f"Manifest needs columns {sorted(REQUIRED)}")
    if any(not all(row[key] and row[key].strip() for key in REQUIRED) for row in rows):
        raise ValueError("Empty manifest field")
    if any(row["license"] not in LICENSES or row["split"] not in {"train", "test"} for row in rows):
        raise ValueError("Unsupported track license or split")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate track IDs")
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    if len(train) < 2 or len(test) < 2 or {row["artist"] for row in train} & {row["artist"] for row in test}:
        raise ValueError("Use at least two tracks per split with disjoint artist IDs")
    return train, test


def features(rows, base):
    vectors = [extract_audio_features(str(base / row["audio"])) for row in rows]
    if any(vector is None for vector in vectors):
        raise ValueError("Feature extraction failed")
    result = np.stack(vectors)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite extracted features")
    return result


def score(vectors, test, k):
    if vectors.ndim != 2 or vectors.shape[0] != len(test) or not vectors.shape[1] or not np.isfinite(vectors).all():
        raise ValueError("Invalid evaluation vectors")
    similarities = cosine_similarity(vectors)
    recalls, hits = [], []
    for index, row in enumerate(test):
        relevant = {
            other for other, candidate in enumerate(test)
            if candidate["genre"] == row["genre"] and candidate["artist"] != row["artist"]
        }
        if not relevant:
            continue
        eligible = [
            other for other, candidate in enumerate(test)
            if candidate["artist"] != row["artist"]
        ]
        ranked = sorted(eligible, key=lambda other: (-similarities[index, other], test[other]["id"]))[:k]
        retrieved = len(set(ranked) & relevant)
        recalls.append(retrieved / len(relevant))
        hits.append(bool(retrieved))
    if not recalls:
        raise ValueError("Evaluation requires cross-artist genre matches")
    return {"recall_at_k": float(np.mean(recalls)), "hit_rate_at_k": float(np.mean(hits)),
            "eligible_queries": len(recalls), "dimensions": vectors.shape[1]}


def external_vectors(path, test):
    with np.load(path, allow_pickle=False) as data:
        ids, vectors = data["track_ids"].tolist(), data["vectors"]
        if len(ids) != len(set(ids)) or len(ids) != len(vectors):
            raise ValueError("External vectors must have one row per unique track ID")
        lookup = dict(zip(ids, vectors))
        return np.stack([lookup[row["id"]] for row in test])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--embedding", action="append", default=[], metavar="NAME=NPZ")
    parser.add_argument("--dimension", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    if args.dimension < 1 or args.k < 1:
        parser.error("dimension and k must be positive")
    train, test = load_manifest(args.manifest)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(features(train, args.manifest.parent))
    x_test = scaler.transform(features(test, args.manifest.parent))
    if not np.any(x_train):
        raise ValueError("Training features need variation")
    dimension = min(args.dimension, len(train) - 1, x_train.shape[1])
    pca = PCA(n_components=dimension, svd_solver="full").fit(x_train)
    model = MLPRegressor(hidden_layer_sizes=(dimension,), activation="tanh",
                         solver="lbfgs", max_iter=600, random_state=args.seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x_train, x_train)
    encoded = np.tanh(x_test @ model.coefs_[0] + model.intercepts_[0])
    results = {
        "pca": score(pca.transform(x_test), test, args.k),
        "chroma_only": score(x_test[:, -2 * CHROMA_BINS:], test, args.k),
        "mfcc_only": score(x_test[:, :-2 * CHROMA_BINS], test, args.k),
        "feature_autoencoder_baseline": {
            **score(encoded, test, args.k),
            "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught),
        },
    }
    for entry in args.embedding:
        name, separator, filename = entry.partition("=")
        if not separator or not name or name in results:
            parser.error("each external embedding requires a unique NAME=NPZ")
        results[name] = score(external_vectors(Path(filename), test), test, args.k)
    print(json.dumps({"train_size": len(train), "test_size": len(test), "seed": args.seed,
                      "k": args.k, "results": results}, indent=2))


if __name__ == "__main__":
    main()
