"""Benchmark held-out ESC-10 retrieval with the official source-grouped folds."""
import argparse
import csv
import json
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from src.embeddings import METHODS, Embedder
from src.feature_extraction import extract_audio_features
from src.index import CosineIndex


def evaluate(root, methods, k, *, yamnet_weights=None):
    with (root / "meta/esc50.csv").open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["esc10"] == "True"]
    if len(rows) != 400 or len({row["filename"] for row in rows}) != 400:
        raise ValueError("Expected all 400 unique ESC-10 clips")
    folds = np.array([int(row["fold"]) for row in rows])
    groups = np.array([row["src_file"] for row in rows])
    labels = {row["filename"]: row["category"] for row in rows}
    if "yamnet" in methods and yamnet_weights is None:
        raise ValueError("Provide --yamnet-weights for the YAMNet method")
    extractors = {}
    if any(method != "yamnet" for method in methods):
        extractors["mfcc_chroma"] = extract_audio_features
    if "yamnet" in methods:
        from src.yamnet_adapter import YamnetEncoder

        extractors["yamnet"] = YamnetEncoder(yamnet_weights)
    features = {}
    extraction_seconds = {}
    for name, extract in extractors.items():
        start = perf_counter()
        vectors = []
        for row in rows:
            feature = extract(str(root / "audio" / row["filename"]))
            if feature is None:
                raise ValueError(f"Cannot extract {row['filename']}")
            vectors.append(feature)
        features[name] = np.stack(vectors)
        extraction_seconds[name] = perf_counter() - start
    results = {}
    for method in methods:
        vectors = features["yamnet" if method == "yamnet" else "mfcc_chroma"]
        metrics = []
        latencies = []
        fit_seconds = 0
        for fold in range(1, 6):
            query = folds == fold
            reference = ~query
            if query.sum() != 80 or set(groups[query]) & set(groups[reference]):
                raise ValueError("Unexpected fold size or overlapping source groups")
            ids = [row["filename"] for row, keep in zip(rows, reference) if keep]
            queries = [row["filename"] for row, keep in zip(rows, query) if keep]
            start = perf_counter()
            if method == "yamnet":
                references, held_out = vectors[reference], vectors[query]
                embedder = None
            else:
                embedder = Embedder(method).fit(vectors[reference])
                references, held_out = embedder.transform(vectors[reference]), vectors[query]
            index = CosineIndex(references, ids)
            fit_seconds += perf_counter() - start
            for name, feature in zip(queries, held_out):
                start = perf_counter()
                vector = feature if embedder is None else embedder.transform(feature[None, :])[0]
                ranked = index.search(vector, k)
                latencies.append((perf_counter() - start) * 1000)
                relevant = sum(labels[item] == labels[name] for item in ids)
                hits = sum(labels[item] == labels[name] for item, _ in ranked)
                metrics.append((hits / len(ranked), hits / relevant))
        precision, recall = np.mean(metrics, axis=0)
        results[method] = {
            "precision_at_k": precision, "recall_at_k": recall,
            "fit_and_index_seconds_total": fit_seconds,
            "transform_and_search_ms_p50": np.median(latencies),
            "transform_and_search_ms_p95": np.percentile(latencies, 95),
            "index_vector_bytes": index.vectors.nbytes,
        }
    return {
        "dataset": "ESC-10", "clips": len(rows), "k": k, "extraction_seconds": extraction_seconds,
        "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--method", choices=(*METHODS, "yamnet"), action="append")
    parser.add_argument("--yamnet-weights", type=Path)
    parser.add_argument("-k", type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.k <= 320:
        parser.error("k must be between 1 and 320")
    try:
        results = evaluate(args.dataset, args.method or METHODS, args.k,
                           yamnet_weights=args.yamnet_weights)
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
