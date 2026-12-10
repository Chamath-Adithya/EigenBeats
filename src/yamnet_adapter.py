"""Optional, externally supplied Google YAMNet encoder for offline evaluation."""
from hashlib import sha256

import librosa
import numpy as np

CHECKPOINT_SHA256 = "13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744"


class YamnetEncoder:
    def __init__(self, weights):
        if sha256(weights.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("YAMNet checkpoint does not match the documented SHA-256")
        import params
        import yamnet

        self.model = yamnet.yamnet_frames_model(params.Params())
        self.model.load_weights(str(weights))

    def __call__(self, path):
        audio, _ = librosa.load(path, sr=16000, mono=True)
        if not len(audio) or not np.isfinite(audio).all():
            raise ValueError(f"Expected finite, nonempty audio in {path}")
        _, embeddings, _ = self.model(audio, training=False)
        return np.asarray(embeddings).mean(axis=0)
