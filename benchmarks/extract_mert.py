"""Extract frozen, time-mean MERT-v1-95M embeddings for the manifest test split."""

import argparse
from hashlib import file_digest
from pathlib import Path

import librosa
import numpy as np

from benchmarks.compare import load_manifest

MODEL_REVISION = "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5"
MODEL_FILES = {
    "config.json": "ea2627c4c7825cd66f3c944b6b966331604c35928174e0100cd4a82829424e32",
    "configuration_MERT.py": "ae0ec2bab8f59c724ba9878a7c20b67210189536ea62d34a56775968e9decb03",
    "modeling_MERT.py": "6c3ee73cef6f0c30ef494f88d96f891fa6925ffe663fa391b512f4b57abecc6c",
    "preprocessor_config.json": "cc5a5e4a5d3b1a758a5ed984b2eaa15bb0522d811d44a9eed82bfca4baa0dc8f",
    "pytorch_model.bin": "a2b8b747f72c06e0595aeae41ae5473f4364938c6b39b2c58be38c48e6bd3fcd",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("checkpoint", type=Path, help=f"Local files from MERT revision {MODEL_REVISION}")
    parser.add_argument("output", type=Path, help="Output NPZ file")
    args = parser.parse_args()

    for name, expected in MODEL_FILES.items():
        with (args.checkpoint / name).open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != expected:
                parser.error(f"Checkpoint file does not match the pinned revision: {name}")

    import torch
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    _, test = load_manifest(args.manifest)
    torch.set_num_threads(2)
    model = AutoModel.from_pretrained(
        args.checkpoint, trust_remote_code=True, local_files_only=True,
        attn_implementation="eager",
    ).eval()
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(args.checkpoint, local_files_only=True)
    rate = 24_000
    block = 5 * rate
    vectors = []
    with torch.inference_mode():
        for row in test:
            audio, _ = librosa.load(args.manifest.parent / row["audio"], sr=rate, mono=True)
            if len(audio) < 400 or not np.isfinite(audio).all():
                raise ValueError(f"Invalid audio for {row['id']}")
            boundaries = list(range(0, len(audio), block))
            if len(boundaries) > 1 and len(audio) - boundaries[-1] < 400:
                boundaries.pop()
            hidden = []
            for start, end in zip(boundaries, boundaries[1:] + [len(audio)]):
                inputs = extractor(audio[start:end], sampling_rate=rate, return_tensors="pt")
                hidden.append(model(**inputs).last_hidden_state[0])
            vectors.append(torch.cat(hidden).mean(dim=0).numpy())
    np.savez_compressed(args.output, track_ids=np.array([row["id"] for row in test]),
                        vectors=np.stack(vectors))


if __name__ == "__main__":
    main()
