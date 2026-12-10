"""
PCA training script for EigenBeats v1.0.
Trains a PCA model on the extracted features to create Audio DNA vectors.
"""

import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import os
from tempfile import NamedTemporaryFile
from src.config import (
    AUDIO_DNA_INDEX_FILE, AUDIO_DNA_PCA_FILE, PCA_MODEL_FILE, SCALER_FILE,
    PROCESSED_DATA_DIR, PCA_COMPONENTS
)
from src.process_features import load_features


def load_and_standardize_features() -> tuple[np.ndarray, np.ndarray, StandardScaler, list]:
    """
    Loads features from pickle file and standardizes them.

    Returns:
        Tuple of (standardized_features, original_features, scaler, track_ids)
    """
    features, track_ids = load_features()

    if not features:
        print("No features found. Please run process_features.py first.")
        return None, None, None, []

    # Convert list of arrays to numpy array
    feature_matrix = np.array(features)
    print(f"Loaded feature matrix: {feature_matrix.shape}")

    # Standardize the features
    scaler = StandardScaler()
    standardized_features = scaler.fit_transform(feature_matrix)

    return standardized_features, feature_matrix, scaler, track_ids


def determine_optimal_components(standardized_features: np.ndarray, variance_threshold: float = 0.95) -> int:
    """
    Determines the optimal number of PCA components to retain a specified amount of variance.

    Args:
        standardized_features: Standardized feature matrix
        variance_threshold: Fraction of variance to retain (default 0.95)

    Returns:
        Optimal number of components
    """
    if standardized_features.shape[0] < 2 or not np.any(standardized_features):
        raise ValueError("PCA requires at least two tracks with differing features.")

    # Fit PCA with all components to analyze explained variance
    pca_full = PCA()
    pca_full.fit(standardized_features)

    # Calculate cumulative explained variance
    cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)

    # Find the number of components needed to reach the threshold
    n_components = np.where(cumulative_variance >= variance_threshold)[0][0] + 1

    print(f"Explained variance with {n_components} components: {cumulative_variance[n_components-1]:.3f}")

    # Plot explained variance (optional, for analysis)
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, 'bo-')
    plt.axhline(y=variance_threshold, color='r', linestyle='--', label=f'{variance_threshold*100}% variance')
    plt.axvline(x=n_components, color='g', linestyle='--', label=f'{n_components} components')
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.title('PCA Explained Variance Analysis')
    plt.legend()
    plt.grid(True)

    # Save plot
    plot_path = os.path.join(PROCESSED_DATA_DIR, 'pca_variance_analysis.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Variance analysis plot saved to {plot_path}")

    return n_components


def train_pca_model(standardized_features: np.ndarray, n_components: int = None) -> PCA:
    """
    Trains the PCA model with the specified number of components.

    Args:
        standardized_features: Standardized feature matrix
        n_components: Number of components (if None, use all)

    Returns:
        Trained PCA model
    """
    if n_components is None:
        n_components = min(standardized_features.shape)

    pca = PCA(n_components=n_components)
    pca.fit(standardized_features)

    print(f"Trained PCA with {n_components} components")
    print(f"Explained variance ratio: {pca.explained_variance_ratio_[:10]}...")  # Show first 10
    print(f"Total explained variance: {np.sum(pca.explained_variance_ratio_):.3f}")

    return pca


def create_audio_dna(pca: PCA, standardized_features: np.ndarray) -> np.ndarray:
    """
    Transforms the standardized features into Audio DNA vectors using the trained PCA.

    Args:
        pca: Trained PCA model
        standardized_features: Standardized feature matrix

    Returns:
        Audio DNA vectors (n_samples x n_components)
    """
    audio_dna = pca.transform(standardized_features)
    print(f"Created Audio DNA with shape: {audio_dna.shape}")
    return audio_dna


def save_models(pca: PCA, scaler: StandardScaler, audio_dna: np.ndarray):
    """
    Saves the trained models and Audio DNA to disk.

    Args:
        pca: Trained PCA model
        scaler: Fitted StandardScaler
        audio_dna: Audio DNA vectors
    """
    # Ensure directory exists
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    # Save PCA model
    with open(PCA_MODEL_FILE, 'wb') as f:
        pickle.dump(pca, f)
    print(f"Saved PCA model to {PCA_MODEL_FILE}")

    # Save scaler
    with open(SCALER_FILE, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"Saved scaler to {SCALER_FILE}")

    # Save Audio DNA
    np.save(AUDIO_DNA_PCA_FILE, audio_dna)
    print(f"Saved Audio DNA to {AUDIO_DNA_PCA_FILE}")


def save_query_index(audio_dna: np.ndarray, track_ids: list[str]) -> None:
    """Publish the vectors and their IDs together for consistent queries."""
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=PROCESSED_DATA_DIR, suffix=".npz", delete=False) as output:
            temporary_path = output.name
            np.savez_compressed(output, vectors=audio_dna, track_ids=np.asarray(track_ids, dtype=str))
        os.replace(temporary_path, AUDIO_DNA_INDEX_FILE)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def main():
    """Main function to run the PCA training pipeline."""
    print("Starting PCA training for EigenBeats v1.0...")

    # Load and standardize features
    standardized_features, original_features, scaler, track_ids = load_and_standardize_features()

    if standardized_features is None:
        return

    if len(set(track_ids)) != len(track_ids):
        raise ValueError("Track IDs must be unique. Rename audio files that share the same basename.")

    # Determine optimal number of components
    optimal_components = determine_optimal_components(standardized_features)
    print(f"Optimal number of PCA components: {optimal_components}")

    # Train PCA model
    pca = train_pca_model(standardized_features, n_components=optimal_components)

    # Create Audio DNA
    audio_dna = create_audio_dna(pca, standardized_features)

    # Save everything
    save_models(pca, scaler, audio_dna)
    save_query_index(audio_dna, track_ids)

    print("PCA training completed successfully!")
    print(f"Audio DNA shape: {audio_dna.shape}")
    print(f"Track IDs: {len(track_ids)} songs processed")


if __name__ == "__main__":
    main()
