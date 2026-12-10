"""Reusable exact cosine search with deterministic tie ordering."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


class CosineIndex:
    """Normalize once and retain row-aligned, unique IDs."""

    def __init__(self, vectors, track_ids):
        matrix = np.asarray(vectors, dtype=np.float32)
        self.track_ids = tuple(track_ids)
        self.positions = {track: i for i, track in enumerate(self.track_ids)}
        if (
            matrix.ndim != 2 or not all(matrix.shape)
            or matrix.shape[0] != len(self.positions)
            or len(self.positions) != len(self.track_ids)
            or not all(isinstance(track, str) and track for track in self.track_ids)
            or not np.isfinite(matrix).all()
        ):
            raise ValueError("Expected finite vectors and one unique nonempty string ID per row")
        norms = np.sqrt(np.einsum("ij,ij->i", matrix, matrix, dtype=np.float64))
        self.vectors = np.empty_like(matrix, order="C")
        np.divide(matrix, np.where(norms > 0, norms, 1)[:, None], out=self.vectors)
        self.vectors.flags.writeable = False

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            return cls(archive["vectors"], archive["track_ids"].tolist())

    def save(self, path):
        path = Path(path)
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                np.savez_compressed(handle, vectors=self.vectors, track_ids=self.track_ids)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def neighbors(self, track_id, k=10):
        row = self.positions[track_id]
        return self.search(self.vectors[row], k=k, exclude=track_id)

    def search(self, vector, k=10, *, exclude=None):
        vector = np.asarray(vector, dtype=np.float32)
        if vector.shape != self.vectors.shape[1:] or not np.isfinite(vector).all():
            raise ValueError("Query must be a finite vector matching the index dimension")
        if k <= 0:
            return []
        norm = np.linalg.norm(vector.astype(np.float64))
        scores = self.vectors @ (vector.astype(np.float64) / (norm or 1)).astype(np.float32)
        np.clip(scores, -1, 1, out=scores)
        if exclude in self.positions:
            scores[self.positions[exclude]] = -np.inf
        count = min(k, len(scores) - (exclude in self.positions))
        if count == 0:
            return []
        # Include ties at the partition boundary before applying row-order tie breaking.
        boundary = np.partition(scores, len(scores) - count)[len(scores) - count]
        better = np.flatnonzero(scores > boundary)
        tied = np.flatnonzero(scores == boundary)[:count - len(better)]
        rows = np.concatenate((better[np.argsort(-scores[better], kind="stable")], tied))
        return [(self.track_ids[row], float(scores[row])) for row in rows]
