# EigenBeats Project Plan

This document provides a detailed, step-by-step plan for developing the EigenBeats project. The plan is divided into three major phases, covering the implementation of the v1.0 baseline, the v2.0 advanced model, and the final benchmarking.

---

## Phase 1: EigenBeats v1.0 (PCA Implementation)

**Goal**: Create a functional baseline system for music similarity using Principal Component Analysis.

### Milestone 1.0: Project Setup & Data Acquisition
*   [ ] **Task 1.0.1: Initialize Project Structure**: Create the directory structure as outlined in the `README.md`.
*   [ ] **Task 1.0.2: Setup Python Environment**: Create a virtual environment and install initial dependencies: `numpy`, `pandas`, `librosa`, `scikit-learn`, `tqdm`, `joblib`. Create a `requirements.txt` file.
*   [ ] **Task 1.0.3: Acquire Dataset**: Download a suitable dataset. The **Free Music Archive (FMA)**, specifically the `fma_small` subset, is highly recommended as it includes audio, metadata, and genre labels for benchmarking. Place the audio files in `data/raw/`.

### Milestone 1.1: Feature Extraction Pipeline
*   [ ] **Task 1.1.1: Create Data Loader**: Write a script (`src/data_loader.py`) that can scan the `data/raw/` directory and find all audio files.
*   [ ] **Task 1.1.2: Implement Feature Extraction**: In `src/feature_extraction.py`, write a function that takes an audio file path and, using `librosa`:
    *   Loads the audio (resampling to a consistent sample rate, e.g., 22050 Hz).
    *   Extracts MFCCs (e.g., 20 coefficients).
    *   Extracts Chroma features (12 features).
*   [ ] **Task 1.1.3: Implement Feature Aggregation**: Create a function that takes the time-series features (MFCCs, Chroma) and computes their `mean` and `standard deviation` across time. Concatenate these stats into a single, fixed-size feature vector for the song.
*   [ ] **Task 1.1.4: Build and Run Processing Script**: Create a main script that iterates through all audio files, applies feature extraction and aggregation, and stores the results (a list of feature vectors and their corresponding track IDs) in a file like `data/processed/features_v1.pkl`. Use `tqdm` to monitor progress.

### Milestone 1.2: PCA Model Training
*   [ ] **Task 1.2.1: Create Training Script**: Write a script `src/models/train_pca.py`.
*   [ ] **Task 1.2.2: Load and Standardize Data**: Load the `features_v1.pkl` file. Use `sklearn.preprocessing.StandardScaler` to normalize the data (mean=0, variance=1). Save the fitted scaler object.
*   [ ] **Task 1.2.3: Train PCA Model**: Instantiate and fit `sklearn.decomposition.PCA` on the standardized data.
*   [ ] **Task 1.2.4: Determine Optimal `k`**: Plot the cumulative explained variance ratio of the PCA components. Select a `k` (number of components) that captures a sufficient amount of variance (e.g., 90-95%).
*   [ ] **Task 1.2.5: Create and Save Final DNA**: Re-train PCA with the chosen `k`. Transform the standardized feature vectors into the final "Audio DNA" vectors. Save the trained PCA model, the scaler, and the final `audio_dna_pca.npy` array.

### Milestone 1.3: Command-Line Query System
*   [ ] **Task 1.3.1: Create Query Script**: Write a script `src/query.py` that accepts a `--track_id` argument.
*   [ ] **Task 1.3.2: Load DNA Vectors**: The script should load the `audio_dna_pca.npy` file and the corresponding track IDs.
*   [ ] **Task 1.3.3: Implement Similarity Search**: Find the DNA vector for the query track ID. Use `sklearn.metrics.pairwise.cosine_similarity` to compute its similarity to all other vectors.
*   [ ] **Task 1.3.4: Display Results**: Print the top 10 most similar track IDs and their similarity scores.

---

## Phase 2: EigenBeats v2.0 (Autoencoder Implementation)

**Goal**: Build a superior similarity model using deep learning to capture non-linear relationships in the audio.

### Milestone 2.0: Advanced Feature Extraction
*   [ ] **Task 2.0.1: Implement Spectrogram Generation**: In `src/feature_extraction.py`, add a function to compute Mel-spectrograms from audio files using `librosa.feature.melspectrogram`. These will be the input to the autoencoder.
*   [ ] **Task 2.0.2: Create Spectrogram Dataset**: Write a script to process all audio files and save their Mel-spectrograms as NumPy arrays in `data/processed/spectrograms/`.

### Milestone 2.1: Autoencoder Model
*   [ ] **Task 2.1.1: Design Model Architecture**: Design a Convolutional Autoencoder using TensorFlow or PyTorch. The architecture should have an encoder part that downsamples the spectrogram to a flat "bottleneck" layer, and a decoder part that reconstructs the spectrogram from the bottleneck.
*   [ ] **Task 2.1.2: Build Training Pipeline**: Create a script to train the autoencoder. It should load the spectrograms, normalize them (e.g., to [0, 1]), and train the model to minimize reconstruction loss (e.g., Mean Squared Error).
*   [ ] **Task 2.1.3: Train and Save the Model**: Train the model until the reconstruction loss converges. Save the entire autoencoder, and, most importantly, save the **encoder part** separately.

### Milestone 2.2: Generate v2.0 "Audio DNA"
*   [ ] **Task 2.2.1: Create Encoding Script**: Write a script that loads the trained encoder.
*   [ ] **Task 2.2.2: Generate and Save v2.0 DNA**: Iterate through all spectrograms, pass them through the encoder, and save the output from the bottleneck layer. This is your new `audio_dna_autoencoder.npy`.

---

## Phase 3: Benchmarking and Evaluation

**Goal**: Quantitatively compare the performance of v1.0 and v2.0 to validate the research hypothesis.

### Milestone 3.0: Unsupervised Clustering
*   [ ] **Task 3.0.1: Load Genre Labels**: Load the track metadata from the FMA dataset, which includes genre information.
*   [ ] **Task 3.0.2: Implement Clustering**: Using `sklearn.cluster.KMeans`, perform clustering on:
    1.  The v1.0 PCA-based "Audio DNA" vectors.
    2.  The v2.0 Autoencoder-based "Audio DNA" vectors.
    *   Set the number of clusters `k` to be the number of top-level genres in your dataset.

### Milestone 3.1: Performance Evaluation
*   [ ] **Task 3.1.1: Evaluate with External Metrics**: If genre labels are available, compare the clustering results against the ground truth using metrics like:
    *   **Adjusted Rand Index (ARI)**
    *   **Adjusted Mutual Information (AMI)**
*   [ ] **Task 3.1.2: Evaluate with Internal Metrics**: Calculate the **Silhouette Score** for both sets of clustered vectors. This metric measures cluster cohesion and separation without needing ground truth labels.
*   [ ] **Task 3.1.3: Document and Compare**: Create a Jupyter notebook in the `notebooks/` directory to perform the evaluation and visualize the results. Conclude which model performs better, confirming the hypothesis from the research report.
*   [ ] **Task 3.1.4: Qualitative Test**: Manually review the recommendations for a few songs from both models. Do the v2.0 recommendations *sound* more coherent?
