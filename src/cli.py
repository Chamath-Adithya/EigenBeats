"""Build an embedding index, look up tracks, or run the local listening demo."""
import argparse
import json
from pathlib import Path

import numpy as np

from src.data_loader import get_audio_files
from src.embeddings import METHODS, Embedder
from src.feature_extraction import extract_audio_features
from src.index import CosineIndex


def build_index(directory, method):
    paths = [Path(path) for path in get_audio_files(directory)]
    if not paths:
        raise ValueError("No supported audio files found")
    features = []
    for path in paths:
        feature = extract_audio_features(str(path))
        if feature is None:
            raise ValueError(f"Cannot extract {path}")
        features.append(feature)
    features = np.stack(features)
    ids = [path.relative_to(directory).as_posix() for path in paths]
    return CosineIndex(Embedder(method).fit(features).transform(features), ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("directory", type=Path)
    build.add_argument("index", type=Path)
    build.add_argument("--method", choices=METHODS, default="pca")
    query = commands.add_parser("query")
    query.add_argument("index", type=Path)
    query.add_argument("track")
    query.add_argument("-k", type=int, default=5)
    demo = commands.add_parser("demo")
    demo.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        if args.command == "build":
            build_index(args.directory, args.method).save(args.index)
        elif args.command == "query":
            results = CosineIndex.load(args.index).neighbors(args.track, args.k)
            print(json.dumps([{"track": track, "cosine": score} for track, score in results]))
        else:
            from src.demo import serve

            serve(args.port)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
