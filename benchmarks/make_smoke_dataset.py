"""Generate original synthetic audio for a benchmark plumbing check."""
import argparse
import csv
import wave
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    sample_rate = 22050
    time = np.arange(sample_rate * 3) / sample_rate
    for genre, base_frequency in (("low", 110), ("high", 440)):
        for index in range(4):
            track = f"{genre}-{index}"
            filename = f"{track}.wav"
            pitch = base_frequency * (1 + index / 20)
            signal = 0.4 * np.sin(2 * np.pi * pitch * time)
            signal += 0.1 * np.sin(2 * np.pi * pitch * 2 * time)
            with wave.open(str(args.output / filename), "wb") as audio:
                audio.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
                audio.writeframes((signal * 32767).astype("<i2").tobytes())
            rows.append({"id": track, "audio": filename, "artist": track, "genre": genre,
                         "split": "train" if index < 2 else "test", "license": "CC0-1.0",
                         "source": "locally generated", "attribution": "synthetic benchmark fixture"})
    with (args.output / "tracks.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
