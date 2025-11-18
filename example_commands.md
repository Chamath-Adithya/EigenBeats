# EigenBeats Example Commands

This file contains example commands for using the EigenBeats music similarity system.

## Prerequisites

Before running any commands, ensure you have:
1. Activated the virtual environment: `source venv/bin/activate`
2. Processed audio features and trained the PCA model

## Basic Workflow

### 1. Feature Extraction
```bash
# Extract features from audio files in data/raw/
python -m src.process_features
```

### 2. Train PCA Model
```bash
# Train the PCA model on extracted features
python -m src.models.train_pca
```

### 3. Query Similar Songs
```bash
# Find songs similar to track ID '000002'
python -m src.query --track_id 000002

# Find top 5 similar songs
python -m src.query --track_id 000002 --top_k 5
```

## Advanced Queries

### Different Track IDs
```bash
# Query with different track IDs
python -m src.query --track_id 000005
python -m src.query --track_id 000010
python -m src.query --track_id 000140
```

### Custom Number of Results
```bash
# Get top 10 similar songs
python -m src.query --track_id 000002 --top_k 10

# Get only top 3 similar songs
python -m src.query --track_id 000002 --top_k 3
```

## Batch Processing Examples

### Process Multiple Queries
```bash
# Query multiple tracks in sequence
for track in 000002 000005 000010; do
    echo "=== Similar songs to $track ==="
    python -m src.query --track_id $track --top_k 5
    echo
done
```

### Save Query Results to File
```bash
# Save results to a file
python -m src.query --track_id 000002 --top_k 10 > results_000002.txt
```

## Troubleshooting Commands

### Check Available Track IDs
```bash
# List first 10 track IDs from the dataset
python -c "from src.process_features import load_features; _, ids = load_features(); print('Available track IDs:', ids[:10])"
```

### Verify Model Files Exist
```bash
# Check if processed files exist
ls -la data/processed/
```

### Check Python Path
```bash
# Verify Python can import src modules
python -c "import src.config; print('Config loaded successfully')"
```

## Development Commands

### Run Tests
```bash
# Run test scripts (if available)
python -m pytest tests/
```

### Generate Sample Audio
```bash
# Create sample audio files for testing
python create_sample_audio.py
```

### View Feature Statistics
```bash
# Load and display feature matrix info
python -c "
from src.process_features import load_features
features, track_ids = load_features()
print(f'Feature matrix shape: {features.shape}')
print(f'Number of tracks: {len(track_ids)}')
print(f'Feature dimensions: {len(features[0]) if features else 0}')
"
```

### View Audio DNA Statistics
```bash
# Load and display Audio DNA info
python -c "
import numpy as np
from src.config import AUDIO_DNA_PCA_FILE
dna = np.load(AUDIO_DNA_PCA_FILE)
print(f'Audio DNA shape: {dna.shape}')
print(f'Audio DNA dimensions: {dna.shape[1]}')
print(f'Mean vector magnitude: {np.mean(np.linalg.norm(dna, axis=1)):.3f}')
"
```

## Complete Pipeline Example

```bash
# Full pipeline from scratch
echo "=== Setting up environment ==="
python3 -m venv venv
source venv/bin/activate
pip install numpy librosa scikit-learn tqdm joblib matplotlib pydub

echo "=== Generating sample data ==="
python create_sample_audio.py

echo "=== Processing features ==="
python -m src.process_features

echo "=== Training PCA model ==="
python -m src.models.train_pca

echo "=== Querying similar songs ==="
python -m src.query --track_id 000002 --top_k 5

echo "=== Pipeline complete! ==="
```

## Custom Usage Examples

### Compare Multiple Tracks
```bash
# Compare similarity between specific pairs
python -c "
import numpy as np
from src.config import AUDIO_DNA_PCA_FILE
from src.process_features import load_features
from sklearn.metrics.pairwise import cosine_similarity

# Load data
dna = np.load(AUDIO_DNA_PCA_FILE)
_, track_ids = load_features()

# Find indices
idx1 = track_ids.index('000002')
idx2 = track_ids.index('000005')

# Calculate similarity
sim = cosine_similarity([dna[idx1]], [dna[idx2]])[0][0]
print(f'Similarity between 000002 and 000005: {sim:.3f}')
"
```

### Analyze Model Performance
```bash
# Check explained variance
python -c "
import pickle
from src.config import PCA_MODEL_FILE

with open(PCA_MODEL_FILE, 'rb') as f:
    pca = pickle.load(f)

print('Explained variance ratios:')
for i, ratio in enumerate(pca.explained_variance_ratio_[:10]):
    print(f'Component {i+1}: {ratio:.4f}')

print(f'Total explained variance: {sum(pca.explained_variance_ratio_):.4f}')
"
```

## Notes

- Always activate the virtual environment before running commands
- Track IDs must match filenames without extensions
- The system uses cosine similarity for finding similar songs
- Results are ranked by similarity score (higher is more similar)
- Processing large datasets may take significant time
