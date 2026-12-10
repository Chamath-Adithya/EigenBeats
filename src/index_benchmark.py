"""Time repeated k=10 searches over a seeded synthetic catalog."""
import argparse
import json
import resource
from time import perf_counter

import numpy as np

from src.index import CosineIndex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=100000)
    parser.add_argument("--dimensions", type=int, default=64)
    parser.add_argument("--queries", type=int, default=200)
    args = parser.parse_args()
    if min(args.rows, args.dimensions, args.queries) < 1:
        parser.error("Workload sizes must be positive")
    rng = np.random.default_rng(42)
    ids = [str(row) for row in range(args.rows)]
    vectors = rng.standard_normal((args.rows, args.dimensions), dtype=np.float32)
    start = perf_counter()
    index = CosineIndex(vectors, ids)
    build_seconds = perf_counter() - start
    del vectors
    queries = rng.choice(ids, size=args.queries)
    index.neighbors(queries[0])
    elapsed = []
    for track in queries:
        start = perf_counter()
        index.neighbors(track)
        elapsed.append(1000 * (perf_counter() - start))
    print(json.dumps({
        **vars(args), "k": 10, "seed": 42, "build_seconds": build_seconds,
        "query_ms_p50": np.median(elapsed),
        "query_ms_p95": np.percentile(elapsed, 95),
        "vector_bytes": index.vectors.nbytes,
        "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }, indent=2))


if __name__ == "__main__":
    main()
