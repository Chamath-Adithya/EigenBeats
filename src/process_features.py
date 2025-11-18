"""
Script to process the entire audio dataset and extract features.
Saves the feature vectors and track IDs to a pickle file.
"""

import pickle
import numpy as np
from tqdm import tqdm
from typing import List, Tuple
from src.data_loader import load_audio_dataset
from src.feature_extraction import extract_audio_features
from src.config import FEATURES_FILE, PROCESSED_DATA_DIR
import os


def process_dataset() -> Tuple[List[np.ndarray], List[str]]:
    """
    Processes the entire audio dataset by extracting features from all files.

    Returns:
        Tuple[List[np.ndarray], List[str]]: Tuple of (feature_vectors, track_ids)
    """
    # Load audio files and track IDs
    audio_files, track_ids = load_audio_dataset()

    if not audio_files:
        print("No audio files found. Please add audio files to the data/raw/ directory.")
        return [], []

    # Ensure processed directory exists
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    feature_vectors = []
    valid_track_ids = []

    print("Extracting features from audio files...")

    for file_path, track_id in tqdm(zip(audio_files, track_ids), total=len(audio_files)):
        features = extract_audio_features(file_path)
        if features is not None:
            feature_vectors.append(features)
            valid_track_ids.append(track_id)
        else:
            print(f"Skipping {track_id} due to extraction failure")

    print(f"Successfully processed {len(feature_vectors)} out of {len(audio_files)} files")

    return feature_vectors, valid_track_ids


def save_features(feature_vectors: List[np.ndarray], track_ids: List[str], output_file: str = FEATURES_FILE):
    """
    Saves the feature vectors and track IDs to a pickle file.

    Args:
        feature_vectors (List[np.ndarray]): List of feature vectors.
        track_ids (List[str]): List of corresponding track IDs.
        output_file (str): Path to save the pickle file.
    """
    data = {
        'features': feature_vectors,
        'track_ids': track_ids
    }

    with open(output_file, 'wb') as f:
        pickle.dump(data, f)

    print(f"Saved features to {output_file}")
    print(f"Feature matrix shape: {len(feature_vectors)} x {len(feature_vectors[0]) if feature_vectors else 0}")


def load_features(input_file: str = FEATURES_FILE) -> Tuple[List[np.ndarray], List[str]]:
    """
    Loads feature vectors and track IDs from a pickle file.

    Args:
        input_file (str): Path to the pickle file.

    Returns:
        Tuple[List[np.ndarray], List[str]]: Tuple of (feature_vectors, track_ids)
    """
    if not os.path.exists(input_file):
        print(f"Features file {input_file} does not exist.")
        return [], []

    with open(input_file, 'rb') as f:
        data = pickle.load(f)

    return data['features'], data['track_ids']


if __name__ == "__main__":
    # Process the dataset
    features, ids = process_dataset()

    if features:
        # Save the results
        save_features(features, ids)
    else:
        print("No features extracted. Exiting.")
