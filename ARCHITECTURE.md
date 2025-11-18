# EigenBeats Architecture

This document outlines the high-level architecture and data flow for the EigenBeats project. The system is designed as a pipeline that transforms raw audio files into meaningful, low-dimensional vectors ("Audio DNA") which can then be used for similarity search.

## System Components

The architecture consists of the following key components:

1.  **Data Ingestion**: Loads audio files from a specified dataset directory.
2.  **Feature Extractor**: Processes raw audio waveforms to extract perceptually relevant features.
3.  **Feature Aggregator**: Converts time-varying features into a single, fixed-size vector for each song.
4.  **Dimensionality Reducer**: The core of the project. This component takes the high-dimensional feature vectors and projects them into a low-dimensional "Eigen-space".
    *   **v1.0**: Uses a pre-trained Principal Component Analysis (PCA) model.
    *   **v2.0**: Uses a trained deep learning Autoencoder (specifically, the encoder part).
5.  **Vector Store**: A storage system for the final "Audio DNA" vectors and their corresponding track IDs.
6.  **Query Engine**: Takes a query song's DNA and uses a similarity metric (Cosine Similarity) to find the nearest neighbors in the Vector Store.

## Data Flow Diagram

The data flows through the system in two distinct phases: an offline **Indexing Pipeline** (to process and store the music library) and an online **Query Pipeline** (to find similar songs).

### 1. Indexing Pipeline (Offline)

This pipeline is run once to process the entire music dataset.

```
[Audio Files] -> [1. Data Ingestion] -> [2. Feature Extractor] -> [3. Feature Aggregator] -> [High-Dim Vectors]
                                                                                                  |
                                                                                                  v
                                                                                    [4. Dimensionality Reducer]
                                                                                                  |
                                                                                                  v
                                                              [Low-Dim "Audio DNA" Vectors] -> [5. Vector Store]
```

*   **Input**: A collection of audio files (e.g., .mp3, .wav).
*   **Process**: Each file is loaded, and its features are extracted and aggregated. The resulting high-dimensional vectors are then fed into the dimensionality reduction model (PCA or Autoencoder) to produce the final "Audio DNA".
*   **Output**: The "Audio DNA" vectors are saved in the Vector Store for later retrieval.

### 2. Query Pipeline (Online)

This pipeline is run each time a user wants to find songs similar to a specific track.

```
[Query Track ID] -> [Query Engine] --(gets query vector)--> [5. Vector Store]
                          |
                          |--(compares against all other vectors)--> [5. Vector Store]
                          |
                          v
                  [List of Top 10 Similar Track IDs]
```

*   **Input**: The ID of a query song.
*   **Process**: The Query Engine retrieves the pre-computed "Audio DNA" of the query song from the Vector Store. It then computes the Cosine Similarity between this query vector and all other vectors in the store.
*   **Output**: A ranked list of the top N tracks that are most similar to the query song.
