"""
Configuration file for EigenBeats project.
Contains paths, constants, and hyperparameters.
"""

import os

# Project root directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data directories
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')

# Audio processing parameters
SAMPLE_RATE = 22050  # Standard sample rate for librosa
MFCC_COEFFS = 20  # Number of MFCC coefficients
CHROMA_BINS = 12  # Number of chroma bins

# PCA parameters (to be determined)
PCA_COMPONENTS = None  # Will be set after analysis

# File paths for saved models and data
FEATURES_FILE = os.path.join(PROCESSED_DATA_DIR, 'features_v1.pkl')
AUDIO_DNA_PCA_FILE = os.path.join(PROCESSED_DATA_DIR, 'audio_dna_pca.npy')
AUDIO_DNA_INDEX_FILE = os.path.join(PROCESSED_DATA_DIR, 'audio_dna_index.npz')
PCA_MODEL_FILE = os.path.join(PROCESSED_DATA_DIR, 'pca_model.pkl')
SCALER_FILE = os.path.join(PROCESSED_DATA_DIR, 'scaler.pkl')

# Supported audio file extensions
AUDIO_EXTENSIONS = ['.mp3', '.wav', '.flac', '.ogg', '.m4a']
