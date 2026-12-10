import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.demo import generate
from src.cli import build_index
from src.embeddings import METHODS, Embedder
from src.feature_extraction import extract_audio_features
from src.index import CosineIndex


class FeatureTests(unittest.TestCase):
    def test_short_wav_has_fixed_dimension(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "short.wav"
            sf.write(path, np.sin(np.arange(120) * 0.1), 22050)
            vector = extract_audio_features(str(path))
        self.assertEqual(vector.shape, (64,))
        self.assertTrue(np.isfinite(vector).all())

    def test_all_embeddings_support_held_out_inputs(self):
        training = np.random.default_rng(13).normal(size=(64, 8))
        for method in METHODS:
            with self.subTest(method=method):
                embedder = Embedder(method, dimensions=4).fit(training)
                width = 8 if method == "scaled" else 4
                self.assertEqual(embedder.transform(training[:2] + 0.1).shape, (2, width))


class IndexTests(unittest.TestCase):
    def test_partition_matches_full_stable_sort(self):
        vectors = np.random.default_rng(42).integers(-2, 3, size=(100, 8))
        vectors[:6] = vectors[0]
        index = CosineIndex(vectors, [str(i) for i in range(len(vectors))])
        query = index.vectors[0]
        scores = index.vectors @ query
        scores[0] = -np.inf
        expected = np.argsort(-np.clip(scores, -1, 1), kind="stable")
        for k in (0, 1, 3, 50, 101):
            actual = [int(track) for track, _ in index.neighbors("0", k)]
            self.assertEqual(actual, [i for i in expected if i != 0][:k])

    def test_rejects_misaligned_and_nonfinite_rows(self):
        for vectors, ids in [([[1], [2]], ["x", "x"]), ([[np.nan]], ["x"]), ([[1]], [])]:
            with self.assertRaises(ValueError):
                CosineIndex(vectors, ids)

    def test_generated_audio_build_and_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generate(root)
            index = build_index(root, "pca")
            target = root / "index.npz"
            index.save(target)
            loaded = CosineIndex.load(target)
            name = loaded.track_ids[0]
            results = loaded.neighbors(name, 3)
            self.assertEqual(len(results), 3)
            self.assertNotIn(name, [item for item, _ in results])
            np.testing.assert_allclose(index.vectors, loaded.vectors, atol=1e-7)
