# EigenBeats Teaching Guide

## 🎵 Welcome to EigenBeats!

This guide will teach you how music similarity works using mathematics and machine learning. We'll explore how EigenBeats analyzes audio to find songs that "sound" similar, even without knowing their genres or artist information.

---

## 📚 Table of Contents

1. [What is Audio Similarity?](#what-is-audio-similarity)
2. [The Mathematics Behind Music](#the-mathematics-behind-music)
3. [Feature Extraction Deep Dive](#feature-extraction-deep-dive)
4. [Dimensionality Reduction with PCA](#dimensionality-reduction-with-pca)
5. [Measuring Similarity](#measuring-similarity)
6. [How EigenBeats Works](#how-eigenbeats-works)
7. [Hands-on Learning](#hands-on-learning)
8. [Advanced Concepts](#advanced-concepts)

---

## 🎯 What is Audio Similarity?

### Traditional Music Discovery
Most music platforms recommend songs based on:
- **Genre tags** (Rock, Pop, Jazz)
- **User listening history**
- **Artist similarity**
- **Playlist co-occurrence**

### Content-Based Similarity (EigenBeats Approach)
EigenBeats analyzes the **actual audio content** to find songs that sound similar, regardless of:
- Genre labels
- Artist names
- Release dates
- Cultural context

**Example**: A folk song and a classical piece might be similar if they share the same melodic patterns or harmonic structures.

---

## 🔢 The Mathematics Behind Music

### Audio as Data
When you play a song, you're hearing **sound waves** - vibrations in air that our ears interpret as music.

**Digital audio** represents these waves as **numbers**:
- **Sample Rate**: How many measurements per second (44,100 Hz for CD quality)
- **Bit Depth**: Precision of each measurement (16-bit = 65,536 possible values)
- **Channels**: Mono (1) or Stereo (2)

### Time-Domain vs Frequency-Domain
**Time Domain**: Audio as amplitude over time
```
[0.1, 0.2, -0.1, 0.3, -0.2, ...]
```

**Frequency Domain**: Audio as strength of different frequencies
```
Frequency 100Hz: 0.8
Frequency 200Hz: 0.3
Frequency 500Hz: 0.1
...
```

---

## 🎛️ Feature Extraction Deep Dive

### MFCCs (Mel-Frequency Cepstral Coefficients)

MFCCs are the "fingerprint" of how something sounds to human ears.

#### Why "Mel-Frequency"?
- **Mel Scale**: Human perception of frequency is logarithmic
- Low frequencies (bass) are perceived differently than high frequencies (treble)
- A3 note (220Hz) to A4 note (440Hz) sounds like doubling in pitch

#### How MFCCs Work
1. **FFT**: Convert time-domain audio to frequency-domain
2. **Mel Filterbank**: Apply 26-40 triangular filters spaced on Mel scale
3. **Log Compression**: Take logarithm (human hearing is logarithmic)
4. **DCT**: Convert to cepstral coefficients (time-domain of frequency-domain)

#### What Each Coefficient Represents
- **MFCC 0**: Overall loudness/energy
- **MFCC 1-3**: Spectral shape (brightness/darkness)
- **MFCC 4-12**: Formant structure (vowel sounds in speech, timbre in music)
- **MFCC 13-19**: Fine details of spectral envelope

### Chroma Features

Chroma represents **pitch classes** regardless of octave.

#### The Chroma Circle
```
C     C#    D     D#    E     F
   ↗                       ↙
F#    G     G#    A     A#    B
   ↖                       ↘
```

#### Why 12 Bins?
- **12 semitones** in Western music (C, C#, D, D#, E, F, F#, G, G#, A, A#, B)
- **Octave equivalence**: C4 and C5 sound "similar" in pitch class
- **Transposition invariance**: Same melody in different keys

#### Chroma Calculation
1. **STFT**: Short-time Fourier transform
2. **Pitch estimation**: Map frequencies to pitch classes
3. **Sum energy**: Aggregate energy across all octaves for each pitch class

---

## 📊 Dimensionality Reduction with PCA

### The Problem
Raw audio features create **high-dimensional** data:
- MFCCs: 20 coefficients × 2 statistics = 40 dimensions
- Chroma: 12 bins × 2 statistics = 24 dimensions
- **Total: 64 dimensions per song**

With 1000 songs: 64,000-dimensional space!

### Principal Component Analysis (PCA)

PCA finds the **most important directions** of variation in the data.

#### Mathematical Foundation
Given data matrix **X** (songs × features), PCA finds:
- **Principal Components**: Directions of maximum variance
- **Eigenvalues**: Amount of variance explained by each component
- **Eigenvectors**: The directions themselves

#### The "Eigen" in EigenBeats
- **Eigenvectors** = Principal directions of musical variation
- **Eigenvalues** = Importance of each direction
- **Eigen-decomposition** = Breaking down musical variation into components

#### Dimensionality Reduction
- **Original**: 64 dimensions per song
- **After PCA**: 6-10 dimensions (95%+ variance preserved)
- **Compression**: 90%+ reduction in storage/computation

---

## 📏 Measuring Similarity

### Cosine Similarity

Cosine similarity measures the **angle** between two vectors:

```
cosine_similarity(A, B) = (A • B) / (|A| × |B|)
```

#### Why Cosine Similarity?
- **Scale invariant**: Doesn't depend on vector magnitude
- **Direction focused**: Measures relative orientation
- **Bounded**: Always between -1 and +1
- **Intuitive**: 90° angle = 0 similarity, 0° angle = perfect similarity

#### Interpretation
- **+1.0**: Identical direction (very similar)
- **0.0**: Perpendicular (unrelated)
- **-1.0**: Opposite direction (very different)

### Euclidean Distance
Alternative measure: straight-line distance between points.

**When to use each:**
- **Cosine**: When magnitude doesn't matter (song loudness varies)
- **Euclidean**: When magnitude is important (exact matches needed)

---

## 🚀 How EigenBeats Works

### The Complete Pipeline

#### 1. Data Ingestion
```python
# Scan directory for audio files
audio_files = ['song1.mp3', 'song2.wav', 'song3.flac']
track_ids = ['song1', 'song2', 'song3']
```

#### 2. Feature Extraction
```python
for each audio file:
    # Load audio at 22,050 Hz
    audio, sr = librosa.load(file, sr=22050)

    # Extract MFCCs (20 coefficients)
    mfcc = librosa.feature.mfcc(audio, sr=sr, n_mfcc=20)

    # Extract Chroma (12 bins)
    chroma = librosa.feature.chroma_stft(audio, sr=sr)

    # Aggregate: mean and std across time
    features = np.concatenate([
        np.mean(mfcc, axis=1), np.std(mfcc, axis=1),
        np.mean(chroma, axis=1), np.std(chroma, axis=1)
    ])
```

#### 3. Standardization
```python
# Center data: mean = 0, variance = 1
scaler = StandardScaler()
features_standardized = scaler.fit_transform(features)
```

#### 4. PCA Training
```python
# Find optimal components (95% variance)
pca = PCA()
pca.fit(features_standardized)

# Calculate cumulative variance
cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
n_components = np.where(cumulative_variance >= 0.95)[0][0] + 1

# Retrain with optimal components
pca_final = PCA(n_components=n_components)
audio_dna = pca_final.fit_transform(features_standardized)
```

#### 5. Similarity Search
```python
def find_similar_songs(query_id, audio_dna, track_ids, top_k=10):
    # Get query vector
    query_idx = track_ids.index(query_id)
    query_vector = audio_dna[query_idx]

    # Calculate similarities
    similarities = cosine_similarity([query_vector], audio_dna)[0]

    # Sort by similarity (descending)
    sorted_indices = np.argsort(similarities)[::-1]

    # Return top matches (excluding self)
    results = []
    for idx in sorted_indices[1:top_k+1]:
        results.append((track_ids[idx], similarities[idx]))

    return results
```

---

## 🛠️ Hands-on Learning

### Experiment 1: Feature Visualization

**Goal**: See how MFCCs and Chroma represent different sounds

```python
import librosa
import matplotlib.pyplot as plt

# Load two different sounds
audio1, sr = librosa.load('sample_001.wav')  # Low bass tone
audio2, sr = librosa.load('sample_008.wav')  # White noise

# Extract features
mfcc1 = librosa.feature.mfcc(audio1, sr=sr, n_mfcc=20)
mfcc2 = librosa.feature.mfcc(audio2, sr=sr, n_mfcc=20)

# Plot comparison
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
librosa.display.specshow(mfcc1, sr=sr, x_axis='time')
plt.title('Low Bass Tone - MFCCs')
plt.subplot(1, 2, 2)
librosa.display.specshow(mfcc2, sr=sr, x_axis='time')
plt.title('White Noise - MFCCs')
plt.show()
```

**Observation**: Notice how different sounds create distinct MFCC patterns!

### Experiment 2: PCA Variance Analysis

**Goal**: Understand how much information is preserved

```python
from sklearn.decomposition import PCA
import numpy as np

# Load your features (e.g., from EigenBeats processing 8000 songs)
features = np.random.randn(7997, 64)  # Real EigenBeats features shape

# Fit PCA
pca = PCA()
pca.fit(features)

# Plot explained variance
plt.figure(figsize=(10, 6))
plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.title('PCA Explained Variance')
plt.grid(True)
plt.show()

# Find components for 95% variance
cumulative = np.cumsum(pca.explained_variance_ratio_)
n_components_95 = np.where(cumulative >= 0.95)[0][0] + 1
print(f"Components needed for 95% variance: {n_components_95}")
```

### Experiment 3: Similarity Exploration

**Goal**: Test different similarity measures

```python
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
import numpy as np

# Two example vectors
vector1 = np.array([1, 2, 3, 4, 5])
vector2 = np.array([2, 3, 4, 5, 6])  # Similar but shifted
vector3 = np.array([-1, -2, -3, -4, -5])  # Opposite

print("Cosine similarities:")
print(f"Vector1 vs Vector2: {cosine_similarity([vector1], [vector2])[0][0]:.3f}")
print(f"Vector1 vs Vector3: {cosine_similarity([vector1], [vector3])[0][0]:.3f}")

print("\nEuclidean distances:")
print(f"Vector1 vs Vector2: {euclidean_distances([vector1], [vector2])[0][0]:.3f}")
print(f"Vector1 vs Vector3: {euclidean_distances([vector1], [vector3])[0][0]:.3f}")
```

---

## 🎓 Advanced Concepts

### Information Theory Perspective

**Entropy**: Measure of unpredictability
- **Low entropy**: Pure tones, simple rhythms
- **High entropy**: White noise, complex music

**Mutual Information**: How much information two songs share
- **High MI**: Similar musical structures
- **Low MI**: Different musical content

### Perceptual Audio Features

**Psychoacoustics**: How humans perceive sound
- **Masking**: Loud sounds hide quiet ones
- **Critical bands**: Frequency resolution of human hearing
- **Timbre perception**: Why instruments sound different

### Deep Learning Extensions (v2.0)

**Autoencoders**: Neural networks that learn efficient representations
```
Input Audio → Encoder → Bottleneck (DNA) → Decoder → Reconstructed Audio
```

**Convolutional Autoencoders**: Use convolutional layers for spatial patterns in spectrograms

**Variational Autoencoders**: Generate new music by sampling from learned distributions

### Evaluation Metrics

**Intrinsic Evaluation**:
- Reconstruction error (how well can we recreate the input)
- Clustering quality (do similar songs cluster together?)

**Extrinsic Evaluation**:
- User studies (do people agree with recommendations?)
- A/B testing (does the system improve user engagement?)

---

## 🧠 Key Takeaways

1. **Music is Mathematics**: Songs can be represented as vectors in high-dimensional space

2. **Dimensionality Matters**: PCA reduces 64 dimensions to 6-10 while preserving 95%+ of information

3. **Similarity is Angle**: Cosine similarity measures how "aligned" two songs are in musical space

4. **Features Matter**: MFCCs capture timbre, Chroma captures harmony, together they represent musical essence

5. **Content Over Metadata**: Audio analysis finds similarity that genre tags miss

6. **Scalability**: The same math works for 10 songs or 10 million songs

---

## 🚀 Next Steps

1. **Experiment**: Try the system with your own music collection
2. **Extend**: Add new features (spectral centroid, rhythm patterns)
3. **Compare**: Implement different similarity measures
4. **Scale**: Process larger datasets
5. **Deepen**: Explore v2.0 with autoencoders

**Remember**: Every great music discovery system started with understanding the math behind the music! 🎵✨
