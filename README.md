# EigenBeats

> Beyond the Playlist: Using Linear Algebra to Discover a Song's "Audio DNA"

EigenBeats is a content-based music similarity engine that uses machine learning to find perceptually similar songs. Instead of relying on subjective genre tags or collaborative filtering, it analyzes the audio content of music directly to compute a unique mathematical "fingerprint" or "Audio DNA" for each track.

This project is inspired by the idea that the core essence of a song—its timbre, harmony, and energy—can be represented mathematically.

## Core Concepts

The project is divided into two main versions, as outlined in the [research report](Audio%20DNA%20Project%20Research%20Report.pdf):

1.  **EigenBeats v1.0**: A foundational model using **Principal Component Analysis (PCA)**. It extracts low-level audio features (MFCCs and Chroma) and uses PCA to find the principal components of musical variation across a dataset. This creates a compact and efficient "Audio DNA" for each song.

2.  **EigenBeats v2.0**: An advanced model using a **Deep Learning Autoencoder**. This version learns a more nuanced and powerful representation of the audio by training a neural network to compress and reconstruct song spectrograms. The compressed representation from the autoencoder's "bottleneck" layer serves as the new "Audio DNA".

Similarity between songs is measured by calculating the **Cosine Similarity** between their "Audio DNA" vectors.

## Technology Stack

This project will be developed in Python 3.9+ and will primarily use the following libraries:

*   **Audio Processing**: `librosa`
*   **Numerical & ML**: `numpy`, `scikit-learn`, `pandas`
*   **Deep Learning (for v2.0)**: `tensorflow` or `pytorch`
*   **Data Handling**: `tqdm` for progress bars, `pickle` or `joblib` for saving models.

## Project Structure
```
.
├── data/
│   ├── raw/          # Raw audio files (e.g., from FMA)
│   └── processed/    # Processed features and DNA vectors
├── notebooks/        # Jupyter notebooks for exploration and analysis
├── src/              # Source code for the project
│   ├── __init__.py
│   ├── config.py     # Configuration variables
│   ├── data_loader.py # Scripts for loading and processing data
│   ├── feature_extraction.py # Feature extraction logic
│   ├── models/       # PCA and Autoencoder model code
│   │   └── train_pca.py
│   └── query.py      # Script to query for similar songs
├── tests/            # Test scripts
├── ARCHITECTURE.md
├── database.md
├── plan.md
├── README.md
├── test.md
└── UI.md
```

## Installation

1.  Clone the repository:
    ```bash
    git clone <your-repo-url>
    cd EigenBeats
    ```

2.  Create and activate a virtual environment:
    ```bash
    python -m venv venv
    source venv/bin/activate
    ```

3.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

The project is run via command-line scripts.

1.  **Process Data and Train Model**:
    ```bash
    python src/models/train_pca.py
    ```

2.  **Find Similar Songs**:
    ```bash
    python src/query.py --track_id <ID_of_a_song_in_your_dataset>
    ```
