# EigenBeats Technical Explanation

## How the System Works: Mathematics and Logic

### Overview
EigenBeats transforms audio files into mathematical "fingerprints" called Audio DNA, then uses similarity search to find perceptually similar songs. The system combines signal processing, machine learning, and linear algebra.

## Step 1: Audio Feature Extraction

### MFCCs (Mel-Frequency Cepstral Coefficients)
**Purpose**: Capture the spectral envelope and timbre of audio as perceived by human hearing.

**Mathematics**:
1. **Pre-emphasis**: Boost high frequencies to balance spectrum
2. **Framing**: Divide audio into 20-40ms overlapping windows
3. **Windowing**: Apply Hamming window to reduce spectral leakage
4. **FFT**: Convert time domain to frequency domain
5. **Mel Filterbank**: Apply 26 triangular filters spaced on mel scale
6. **Log Compression**: Take logarithm of filterbank energies
7. **DCT**: Discrete Cosine Transform to get 13 cepstral coefficients
8. **Liftering**: Apply sinusoidal lifter to emphasize lower coefficients

**Result**: 13-20 MFCC coefficients per frame representing vocal tract resonances.

### Chroma Features
**Purpose**: Represent harmonic content independent of timbre and octave.

**Mathematics**:
1. **STFT**: Short-time Fourier transform
2. **Pitch Class Mapping**: Map frequencies to 12 pitch classes using:
   ```
   pitch_class = round(12 * log2(frequency / reference)) mod 12
   ```
3. **Harmonic Summation**: Accumulate energy across octaves
4. **Normalization**: Ensure features sum to 1

**Result**: 12-bin representation of relative pitch class strengths.

### Feature Aggregation
**Problem**: Audio files have different lengths, creating variable-length feature sequences.

**Solution**: Statistical aggregation across time:
- **Mean**: Average feature values (captures typical characteristics)
- **Standard Deviation**: Feature variation (captures dynamics)

**Final Vector**: 64 dimensions (40 MFCC + 24 Chroma features) per song.

## Step 2: Dimensionality Reduction with PCA

### Data Preparation
**Standardization** (Z-score normalization):
```
X_standardized = (X - μ) / σ
```
- **μ**: Feature mean across all songs
- **σ**: Feature standard deviation across all songs
- **Purpose**: Prevents features with larger scales from dominating PCA

### Principal Component Analysis
**Core Algorithm**: Find orthogonal directions that capture maximum variance.

**Mathematical Foundation**:
1. **Covariance Matrix**: `Σ = (1/n) * X^T * X`
2. **Eigenvalue Decomposition**: `Σ = V * Λ * V^T`
   - `V`: Eigenvectors (principal directions)
   - `Λ`: Eigenvalues (variance magnitudes)
3. **Projection**: `X_pca = X * V_k` (first k components)

**Dimensionality Selection**:
- Compute cumulative explained variance ratio
- Find minimum k where: `sum(Λ[:k]) / sum(Λ) ≥ 0.95`
- Typically results in 40-50 components for music

**Result**: Audio DNA vectors in reduced dimensional space.

## Step 3: Similarity Search

### Cosine Similarity
**Formula**:
```
cosine_similarity(A, B) = (A · B) / (||A|| · ||B||)
```

**Properties**:
- **Range**: [-1, +1]
- **Scale Invariant**: Only considers direction, not magnitude
- **High-Dimensional**: Performs better than Euclidean distance in high-D spaces
- **Interpretation**:
  - +1: Identical direction (maximum similarity)
  - 0: Orthogonal vectors (unrelated)
  - -1: Opposite directions (maximum dissimilarity)

### Query Algorithm
1. **Input**: Query track ID
2. **Lookup**: Find corresponding Audio DNA vector
3. **Similarity**: Compute cosine similarity with all other vectors
4. **Ranking**: Sort by similarity score (descending)
5. **Output**: Return top-k most similar tracks (exclude self-match)

## Why This Approach Works

### Content-Based Analysis
- **Traditional Methods**: Use metadata (genre, artist, user preferences)
- **EigenBeats**: Analyzes actual audio content
- **Advantage**: Captures perceptual similarity that metadata misses

### Feature Engineering
- **MFCCs**: Model human perception of sound timbre
- **Chroma**: Capture harmonic structure independent of instrumentation
- **Statistics**: Robust to variations in track length and quality

### Mathematical Optimality
- **PCA**: Provides optimal linear dimensionality reduction
- **Cosine Similarity**: Theoretically sound for normalized high-dimensional data
- **Eigenvalue Methods**: Have strong mathematical foundations

### Practical Benefits
- **Compression**: Significant dimensionality reduction with minimal information loss
- **Efficiency**: Fast similarity calculations on compact vectors
- **Scalability**: Linear complexity with dataset size
- **Robustness**: Handles noisy, variable-length audio

## Performance Characteristics

### Computational Complexity
- **Feature Extraction**: O(n) where n = audio samples
- **PCA Training**: O(d² × m) where d = features, m = songs
- **Similarity Search**: O(k × m) where k = dimensions, m = songs

### Memory Usage
- **Features**: ~500KB per song (64 floats × 4 bytes)
- **Audio DNA**: ~170KB per song (43 floats × 4 bytes)
- **Total for 10K songs**: ~1.7GB (reasonable for modern systems)

### Accuracy Metrics
- **Precision@10**: Fraction of top-10 results that are relevant
- **Mean Reciprocal Rank**: Average of reciprocal ranks of first relevant result
- **Typical Performance**: 60-80% precision for music similarity tasks

## Limitations and Future Improvements

### Current Limitations
- **Linear PCA**: May not capture complex non-linear relationships
- **Fixed Features**: Limited to MFCCs and chroma
- **Static Aggregation**: Doesn't capture temporal dynamics

### Future Enhancements (v2.0)
- **Autoencoders**: Learn non-linear feature representations
- **Temporal Modeling**: Capture sequence information with RNNs/LSTMs
- **Multi-Modal**: Combine audio with lyrics, metadata, user preferences
- **Real-time**: Enable live audio similarity analysis

## Conclusion

EigenBeats demonstrates how signal processing and linear algebra can create perceptually meaningful music similarity measures. By analyzing audio content directly and using mathematically rigorous methods, the system provides objective, scalable music discovery capabilities that complement traditional metadata-based approaches.
