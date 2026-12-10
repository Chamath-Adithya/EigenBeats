"""
Feature extraction module for EigenBeats.
Extracts audio features like MFCCs and Chroma from audio files.
"""

import numpy as np
import librosa
from typing import Tuple, Optional
from src.config import SAMPLE_RATE, MFCC_COEFFS, CHROMA_BINS


def load_audio(file_path: str, sr: int = SAMPLE_RATE) -> Tuple[np.ndarray, int]:
    """
    Loads an audio file and resamples it to the specified sample rate.

    Args:
        file_path (str): Path to the audio file.
        sr (int): Target sample rate. Defaults to SAMPLE_RATE.

    Returns:
        Tuple[np.ndarray, int]: Tuple of (audio_waveform, sample_rate)
    """
    try:
        audio, sample_rate = librosa.load(file_path, sr=sr)
        return audio, sample_rate
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return np.array([]), sr


def extract_mfcc(audio: np.ndarray, sr: int = SAMPLE_RATE, n_mfcc: int = MFCC_COEFFS) -> np.ndarray:
    """
    Extracts Mel-frequency cepstral coefficients (MFCCs) from audio.

    Args:
        audio (np.ndarray): Audio waveform.
        sr (int): Sample rate of the audio.
        n_mfcc (int): Number of MFCC coefficients to extract.

    Returns:
        np.ndarray: MFCC features (n_mfcc x time)
    """
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    return mfcc


def extract_chroma(audio: np.ndarray, sr: int = SAMPLE_RATE, n_chroma: int = CHROMA_BINS) -> np.ndarray:
    """
    Extracts chroma features from audio.

    Args:
        audio (np.ndarray): Audio waveform.
        sr (int): Sample rate of the audio.
        n_chroma (int): Number of chroma bins.

    Returns:
        np.ndarray: Chroma features (n_chroma x time)
    """
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr, n_chroma=n_chroma, tuning=0.0)
    return chroma


def aggregate_features(features: np.ndarray) -> np.ndarray:
    """
    Aggregates time-varying features into a fixed-size vector by computing
    mean and standard deviation across time.

    Args:
        features (np.ndarray): Time-varying features (n_features x time)

    Returns:
        np.ndarray: Aggregated features (2 * n_features,)
    """
    if features.ndim == 1:
        # If 1D, just return as is (though this shouldn't happen for our features)
        return features


    mean_features = np.mean(features, axis=1)
    std_features = np.std(features, axis=1)

    aggregated = np.concatenate([mean_features, std_features])
    return aggregated


def extract_audio_features(file_path: str) -> Optional[np.ndarray]:
    """
    Extracts and aggregates audio features from a single audio file.

    Args:
        file_path (str): Path to the audio file.

    Returns:
        Optional[np.ndarray]: Aggregated feature vector, or None if extraction fails.
    """
    # Load audio
    audio, sr = load_audio(file_path)
    if len(audio) == 0 or not np.isfinite(audio).all():
        return None

    try:
        audio = librosa.util.fix_length(audio, size=max(2048, len(audio)))
        power = np.abs(librosa.stft(audio)) ** 2
        mel = librosa.feature.melspectrogram(S=power, sr=sr)
        mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=MFCC_COEFFS)
        chroma = librosa.feature.chroma_stft(
            S=power, sr=sr, n_chroma=CHROMA_BINS, tuning=0.0,
        )
        features = np.concatenate([aggregate_features(mfcc), aggregate_features(chroma)])

        return features

    except Exception as e:
        print(f"Error extracting features from {file_path}: {e}")
        return None


if __name__ == "__main__":
    # Example usage (requires an audio file)
    import sys
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
        features = extract_audio_features(file_path)
        if features is not None:
            print(f"Extracted {len(features)} features from {file_path}")
            print(f"Feature vector shape: {features.shape}")
        else:
            print("Failed to extract features")
    else:
        print("Usage: python feature_extraction.py <audio_file_path>")
