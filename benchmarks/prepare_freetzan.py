"""Download a pinned, license-filtered FreeTZAN benchmark sample."""
import argparse
import csv
import hashlib
import io
import re
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

REVISION = "a272f55063e6ead720fc41656f45c11cb150505c"
BASE = f"https://huggingface.co/datasets/gclef-cmu/freetzan/resolve/{REVISION}/"
LICENSES = {
    "https://creativecommons.org/licenses/by/3.0": "CC-BY-3.0",
    "https://creativecommons.org/licenses/by/4.0": "CC-BY-4.0",
    "https://creativecommons.org/publicdomain/zero/1.0": "CC0-1.0",
}


def read_source(path):
    with urlopen(BASE + path, timeout=30) as response:
        data = response.read(5_000_001)
    if len(data) > 5_000_000:
        raise ValueError(f"Unexpectedly large source file: {path}")
    return data


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    metadata = read_source("metadata.csv")
    candidates = []
    for row in csv.DictReader(io.StringIO(metadata.decode("utf-8"))):
        license_url = row["license_url"].replace("http://", "https://", 1).rstrip("/")
        if (
            license_url in LICENSES and row["split"] in {"train", "test"}
            and row["commercial_ok"] == row["derivatives_ok"] == "True"
            and row["artist_name"] and row["track_title"]
        ):
            candidates.append((row, LICENSES[license_url], license_url))
    test_genres = {row["genre"] for row, _, _ in candidates if row["split"] == "test"}
    train_counts = Counter()
    manifest = []
    for row, license_id, license_url in sorted(candidates, key=lambda item: int(item[0]["track_id"])):
        if row["genre"] not in test_genres:
            continue
        if row["split"] == "train":
            if train_counts[row["genre"]] >= 3:
                continue
            train_counts[row["genre"]] += 1
        source = row["path"]
        if not re.fullmatch(r"audio/(train|test)/[a-z]+/\d+\.mp3", source):
            raise ValueError(f"Unexpected file path for track {row['track_id']}")
        local = Path(source).name
        audio = output / local
        data = audio.read_bytes() if audio.exists() else read_source(source)
        if hashlib.sha1(data).hexdigest() != row["sha1"]:
            raise ValueError(f"Checksum mismatch for {source}")
        audio.write_bytes(data)
        manifest.append({
            "id": row["track_id"], "audio": local, "artist": row["artist_id"],
            "genre": row["genre"], "split": row["split"], "license": license_id,
            "source": row["track_url"] or BASE + source, "attribution": f"{row['artist_name']} — {row['track_title']}",
            "license_url": license_url, "dataset_source": BASE + source, "dataset_sha1": row["sha1"],
        })
    if not manifest:
        raise ValueError("The pinned dataset produced no eligible tracks")
    with (output / "tracks.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    print(f"Wrote {len(manifest)} attributed tracks from revision {REVISION}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
