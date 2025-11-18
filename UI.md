# EigenBeats UI/UX

This document outlines the user interface (UI) and user experience (UX) design for the EigenBeats project. The initial focus of the project is on the core data processing and machine learning pipeline, so the primary interface will be a Command-Line Interface (CLI).

## v1.0 / v2.0: Command-Line Interface (CLI)

The main interface for interacting with the EigenBeats system will be through a set of command-line scripts. This is ideal for a research and development context, as it allows for easy automation, batch processing, and integration into larger workflows.

### Key Scripts

1.  **Data Processing & Training Script**
    *   **Command**: `python src/models/train_pca.py` (for v1.0) or `python src/models/train_autoencoder.py` (for v2.0)
    *   **Function**: Executes the entire offline indexing pipeline:
        *   Loads audio files.
        *   Extracts and aggregates features.
        *   Trains the dimensionality reduction model (PCA or Autoencoder).
        *   Generates and saves the final "Audio DNA" vectors.
    *   **User Experience**: The user runs a single command to process the dataset. Progress should be clearly displayed using a library like `tqdm`. Any configuration (e.g., file paths, model parameters) will be managed in a central `config.py` file.

2.  **Query Script**
    *   **Command**: `python src/query.py --track_id <TRACK_ID> [--model_version v1]`
    *   **Function**: Executes the online query pipeline to find similar songs.
    *   **Arguments**:
        *   `--track_id <TRACK_ID>` (required): The ID of the song to find matches for.
        *   `--model_version <v1|v2>` (optional): Specifies whether to use the PCA or Autoencoder "Audio DNA". Defaults to v1 or the best available model.
        *   `--top_n <N>` (optional): The number of similar tracks to return. Defaults to 10.
    *   **User Experience**: The user provides a song ID and instantly gets a ranked list of the most similar songs, printed to the console.

    *   **Example Output**:
        ```
        Querying for similar songs to track ID: 258
        Using model: PCA (v1.0)
        ---
        Top 10 most similar songs:
        1. Track 1024 (Similarity: 0.985)
        2. Track 512  (Similarity: 0.981)
        3. Track 2048 (Similarity: 0.979)
        ...
        10. Track 3001 (Similarity: 0.965)
        ```

## Future Possibilities: Web-Based GUI

While the core project is CLI-based, a graphical user interface (GUI) would be essential for creating a usable application for end-users. A simple web application would be the most effective way to demonstrate the project's capabilities.

### Conceptual Design

**Backend**: A lightweight web framework like **Flask** or **FastAPI**.
*   The backend would expose a few API endpoints (e.g., `/recommend/<track_id>`).
*   It would load the pre-trained models and "Audio DNA" vectors into memory on startup.
*   When an endpoint is hit, it runs the query and returns the results as JSON.

**Frontend**: A simple HTML, CSS, and JavaScript single-page application.
*   The UI would present a list or grid of songs from the dataset.
*   When a user clicks on a song, the frontend calls the backend API.
*   The results are then displayed in a "Recommended for you" section.

### Key UI Components

1.  **Song Selection View**:
    *   A searchable, filterable list of all songs in the database.
    *   Each entry would show the track title, artist, and maybe album art.

2.  **Recommendation View**:
    *   When a song is selected, this view is populated with the top 10 recommendations.
    *   Each recommended item would be clickable, allowing the user to chain recommendations together and explore the "Eigen-space".

3.  **(Advanced) File Upload**:
    *   An upload button that allows a user to upload their own `.mp3` or `.wav` file.
    *   The backend would process this single file (feature extraction + transformation using the saved models) and return recommendations from the existing database.

This GUI would transform the project from a set of developer tools into a tangible, interactive music discovery experience.
