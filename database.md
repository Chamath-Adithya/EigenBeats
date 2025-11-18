# EigenBeats Database and Data Handling

This document describes the data storage and management strategy for the EigenBeats project. For a research-focused project like this, a traditional SQL/NoSQL database is not immediately necessary. Instead, we will rely on a file-based storage system that is efficient for machine learning workflows.

## Data Storage Strategy

The "database" will consist of a set of files stored in the `data/processed/` directory. This approach is simple, portable, and allows for easy loading of data into memory for model training and querying.

### For EigenBeats v1.0 (PCA)

The following files will be generated and used:

1.  **`features_v1.pkl`**
    *   **Content**: A Python dictionary or list containing the aggregated high-dimensional feature vectors for every track in the dataset, along with their corresponding track IDs.
    *   **Purpose**: Serves as the raw input for the PCA model training pipeline.
    *   **Format**: A serialized Python object using `pickle` or `joblib`.

2.  **`scaler.pkl`**
    *   **Content**: The fitted `StandardScaler` object from `scikit-learn`.
    *   **Purpose**: Must be saved to ensure that any new data (e.g., a query song) is normalized using the *exact same* scaling parameters as the training data.

3.  **`pca_model.pkl`**
    *   **Content**: The fitted `PCA` object from `scikit-learn`.
    *   **Purpose**: Stores the learned principal components. It is used to transform high-dimensional feature vectors into the low-dimensional "Audio DNA".

4.  **`audio_dna_pca.npy`**
    *   **Content**: A 2D NumPy array of shape `(num_songs, k)`, where `k` is the number of principal components. Each row is the final "Audio DNA" for a song.
    *   **Purpose**: This is the primary data file used by the **Query Engine**. It's a compact and memory-efficient representation of the entire music library.

5.  **`track_ids.pkl`**
    *   **Content**: An ordered list of track IDs corresponding to the rows in `audio_dna_pca.npy`.
    *   **Purpose**: Maps the rows of the NumPy array back to the original songs.

### For EigenBeats v2.0 (Autoencoder)

The storage strategy is similar but deals with spectrograms and a different type of model.

1.  **Spectrograms (`data/processed/spectrograms/`)**
    *   **Content**: This directory will contain the Mel-spectrogram for each audio file, saved as individual `.npy` files (e.g., `<track_id>.npy`).
    *   **Purpose**: These are the training data for the autoencoder model.

2.  **`autoencoder_model.h5`** (for TensorFlow/Keras) or **`autoencoder.pth`** (for PyTorch)
    *   **Content**: The full, trained autoencoder model.
    *   **Purpose**: Can be used for further training or for running the full reconstruction process.

3.  **`encoder_model.h5`** or **`encoder.pth`**
    *   **Content**: The **encoder part** of the autoencoder model, saved separately.
    *   **Purpose**: This is the core model for v2.0. It is used to transform spectrograms into the learned "Audio DNA".

4.  **`audio_dna_autoencoder.npy`**
    *   **Content**: A 2D NumPy array of shape `(num_songs, bottleneck_dim)`. Each row is the final learned "Audio DNA" for a song.
    *   **Purpose**: The v2.0 equivalent of `audio_dna_pca.npy`, used by the Query Engine for similarity search.

## Future Scaling: Vector Databases

The file-based approach is perfect for datasets up to a few hundred thousand songs, where the DNA vectors can fit comfortably in memory.

For a production-level system handling millions of tracks, this approach is not scalable. The query process would require a linear scan over the entire dataset, which would be too slow.

The appropriate solution for scaling is a **Vector Database**.

*   **What it is**: A specialized database designed for extremely fast similarity search on high-dimensional vectors (like our "Audio DNA").
*   **How it works**: Vector databases use **Approximate Nearest Neighbor (ANN)** algorithms (e.g., HNSW, LSH) to find the "good enough" closest matches in logarithmic time, avoiding a full dataset scan.
*   **Examples**: `Milvus`, `Pinecone`, `Weaviate`, `Faiss` (a library from Facebook AI).

**Migration Path**: To scale EigenBeats, the `audio_dna_*.npy` file would be ingested into a vector database. The `Query Engine` would then be updated to query the database's API instead of loading the NumPy array and searching it manually.
