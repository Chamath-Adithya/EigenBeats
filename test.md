# EigenBeats Testing and Evaluation Strategy

The success of the EigenBeats project is not measured by traditional software tests alone, but by the quality and coherence of its machine learning model's output. Therefore, the testing strategy is a mix of conventional code validation and rigorous model evaluation.

## 1. Code Validation (Unit & Integration Tests)

These tests ensure the reliability and correctness of the data processing pipeline. They will be placed in the `tests/` directory.

### Unit Tests
Focus on testing individual functions in isolation.

*   **`test_feature_extraction.py`**:
    *   Create a small, silent, or synthetic audio file (`.wav`).
    *   Test that the feature extraction function returns NumPy arrays with the expected shape and data type for MFCCs and Chroma features.
    *   Test the feature aggregation function to ensure it produces a 1D vector of the correct length.

*   **`test_data_loader.py`**:
    *   Create a dummy data directory with a few mock audio files and subdirectories.
    *   Test that the data loader correctly discovers all audio files and ignores other file types.

### Integration Tests
Focus on testing the flow between different components.

*   **`test_pipeline.py`**:
    *   Test the entire v1.0 indexing pipeline on a tiny dataset (e.g., 3-5 audio files).
    *   The test should run the full sequence: feature extraction -> aggregation -> standardization -> PCA transformation.
    *   Assert that the final "Audio DNA" file is created and has the correct dimensions `(num_files, k)`.

## 2. Model Evaluation (The "Real" Test)

This is the most critical part of the project's validation. It answers the question: "Does the model actually work?". The evaluation will be performed in Jupyter notebooks in the `notebooks/` directory for easy visualization and reporting.

### Qualitative Evaluation
This is a subjective but crucial sanity check.

*   **"Listen Test"**:
    *   Pick a few diverse query songs (e.g., a rock song, a classical piece, an electronic track).
    *   Run the query system to get the top 5 recommendations for each.
    *   **Listen to the query song and its recommendations.**
    *   **Ask**: Do the recommendations *sound* similar in terms of mood, texture, or instrumentation? Are they musically coherent?
    *   This should be done for both the v1.0 (PCA) and v2.0 (Autoencoder) models to get a feel for the difference in quality.

### Quantitative Evaluation
This provides objective, numerical evidence of model performance, as outlined in the research report. This is the primary method for comparing v1.0 and v2.0.

*   **Dataset**: This requires a dataset with ground-truth genre labels, such as the **Free Music Archive (FMA)**.

*   **Methodology**:
    1.  Perform unsupervised clustering (e.g., K-Means) on the "Audio DNA" vectors produced by both the PCA and Autoencoder models.
    2.  Evaluate the quality of the resulting clusters using the following metrics:

*   **External Cluster Validation (using genre labels)**:
    *   **Adjusted Mutual Information (AMI)** and **Adjusted Rand Index (ARI)**: These metrics measure the agreement between the clusters found by the model and the ground-truth genre labels. A score closer to 1.0 is better.

*   **Internal Cluster Validation (without genre labels)**:
    *   **Silhouette Score**: This metric measures how similar a song is to its own cluster compared to other clusters. A score closer to 1.0 indicates dense, well-separated clusters. This is useful for evaluating the model's inherent structure without relying on external labels.

*   **Hypothesis to Test**: The v2.0 Autoencoder model will yield significantly higher scores on all these metrics compared to the v1.0 PCA model, proving that it captures the underlying structure of the music more effectively.
