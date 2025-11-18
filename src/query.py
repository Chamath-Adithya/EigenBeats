"""
Query script for EigenBeats.
Finds similar songs to a given track using cosine similarity on Audio DNA vectors.
"""

import numpy as np
import pickle
import argparse
from sklearn.metrics.pairwise import cosine_similarity
from src.config import AUDIO_DNA_PCA_FILE, PCA_MODEL_FILE, SCALER_FILE
from src.process_features import load_features
import os


def load_audio_dna() -> tuple[np.ndarray, list]:
    """
    Loads the Audio DNA vectors and corresponding track IDs.

    Returns:
        Tuple of (audio_dna, track_ids)
    """
    if not os.path.exists(AUDIO_DNA_PCA_FILE):
        print(f"Audio DNA file {AUDIO_DNA_PCA_FILE} not found.")
        print("Please run 'python src/models/train_pca.py' first to train the model.")
        return None, []

    # Load Audio DNA
    audio_dna = np.load(AUDIO_DNA_PCA_FILE)
    print(f"Loaded Audio DNA with shape: {audio_dna.shape}")

    # Load track IDs from features file (they should correspond)
    _, track_ids = load_features()

    if len(track_ids) != audio_dna.shape[0]:
        print("Warning: Mismatch between Audio DNA and track IDs length")
        print(f"Audio DNA has {audio_dna.shape[0]} vectors, but {len(track_ids)} track IDs")

    return audio_dna, track_ids


def find_similar_songs(query_track_id: str, audio_dna: np.ndarray, track_ids: list,
                       top_k: int = 10) -> list[tuple[str, float]]:
    """
    Finds the most similar songs to the query track.

    Args:
        query_track_id: ID of the query track
        audio_dna: Audio DNA vectors for all tracks
        track_ids: List of track IDs
        top_k: Number of similar songs to return

    Returns:
        List of (track_id, similarity_score) tuples
    """
    # Find the index of the query track
    if query_track_id not in track_ids:
        print(f"Track ID '{query_track_id}' not found in the dataset.")
        print(f"Available tracks: {track_ids[:10]}...")  # Show first 10
        return []

    query_idx = track_ids.index(query_track_id)
    query_vector = audio_dna[query_idx].reshape(1, -1)

    # Compute cosine similarity with all other tracks
    similarities = cosine_similarity(query_vector, audio_dna)[0]

    # Get indices of top similar tracks (excluding the query itself)
    # Sort by similarity (descending), skip the first one (self-similarity = 1.0)
    sorted_indices = np.argsort(similarities)[::-1]
    top_indices = sorted_indices[1:top_k+1]  # Skip the first (self)

    # Create results list
    results = []
    for idx in top_indices:
        track_id = track_ids[idx]
        similarity = similarities[idx]
        results.append((track_id, similarity))

    return results


def display_results(query_track_id: str, similar_songs: list[tuple[str, float]]):
    """
    Displays the query results in a formatted way.

    Args:
        query_track_id: ID of the query track
        similar_songs: List of (track_id, similarity_score) tuples
    """
    print(f"\n🎵 EigenBeats: Songs similar to '{query_track_id}'")
    print("=" * 50)

    if not similar_songs:
        print("No similar songs found.")
        return

    for i, (track_id, similarity) in enumerate(similar_songs, 1):
        similarity_percent = similarity * 100
        print(f"{i:2d}. {track_id:<15} - Similarity: {similarity_percent:5.1f}%")

    print("\n" + "=" * 50)


def main():
    """Main function to run the query."""
    parser = argparse.ArgumentParser(description="Find similar songs using EigenBeats")
    parser.add_argument("--track_id", "-t", required=True,
                       help="Track ID to find similar songs for")
    parser.add_argument("--top_k", "-k", type=int, default=10,
                       help="Number of similar songs to return (default: 10)")

    args = parser.parse_args()

    # Load Audio DNA
    audio_dna, track_ids = load_audio_dna()

    if audio_dna is None:
        return

    # Find similar songs
    similar_songs = find_similar_songs(args.track_id, audio_dna, track_ids, args.top_k)

    # Display results
    display_results(args.track_id, similar_songs)


if __name__ == "__main__":
    main()
