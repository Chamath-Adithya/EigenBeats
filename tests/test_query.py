import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src import query
from src.models import train_pca


class QueryTests(unittest.TestCase):
    def test_query_excludes_itself_when_scores_tie(self):
        vectors = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        results = query.find_similar_songs("b", vectors, ["a", "b", "c"], top_k=2)
        self.assertEqual([track for track, _ in results], ["a", "c"])

    def test_index_is_independent_of_current_features(self):
        vectors = np.array([[1.0], [-1.0]])
        with tempfile.TemporaryDirectory() as directory:
            index = Path(directory) / "index.npz"
            with (
                patch.object(train_pca, "PROCESSED_DATA_DIR", directory),
                patch.object(train_pca, "AUDIO_DNA_INDEX_FILE", index),
                patch.object(query, "AUDIO_DNA_INDEX_FILE", index),
                patch.object(query, "load_features", side_effect=AssertionError),
            ):
                train_pca.save_query_index(vectors, ["first", "second"])
                indexed_vectors, indexed_ids = query.load_audio_dna()
        np.testing.assert_array_equal(indexed_vectors, vectors)
        self.assertEqual(indexed_ids, ["first", "second"])

    def test_pca_rejects_constant_features(self):
        with self.assertRaisesRegex(ValueError, "differing features"):
            train_pca.determine_optimal_components(np.zeros((2, 5)))
