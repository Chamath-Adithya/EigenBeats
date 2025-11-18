"""
Data loader module for EigenBeats.
Handles loading and scanning audio files from the dataset.
"""

import os
from typing import List, Tuple
from src.config import RAW_DATA_DIR, AUDIO_EXTENSIONS


def get_audio_files(data_dir: str = RAW_DATA_DIR) -> List[str]:
    """
    Scans the data directory and returns a list of all audio file paths.

    Args:
        data_dir (str): Directory to scan for audio files. Defaults to RAW_DATA_DIR.

    Returns:
        List[str]: List of absolute paths to audio files.
    """
    audio_files = []

    if not os.path.exists(data_dir):
        print(f"Warning: Data directory {data_dir} does not exist.")
        return audio_files

    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if any(file.lower().endswith(ext) for ext in AUDIO_EXTENSIONS):
                full_path = os.path.join(root, file)
                audio_files.append(full_path)

    return sorted(audio_files)


def get_track_ids(audio_files: List[str]) -> List[str]:
    """
    Extracts track IDs from audio file paths.
    Assumes track ID is the filename without extension.

    Args:
        audio_files (List[str]): List of audio file paths.

    Returns:
        List[str]: List of track IDs corresponding to the audio files.
    """
    track_ids = []
    for file_path in audio_files:
        filename = os.path.basename(file_path)
        track_id = os.path.splitext(filename)[0]
        track_ids.append(track_id)
    return track_ids


def load_audio_dataset(data_dir: str = RAW_DATA_DIR) -> Tuple[List[str], List[str]]:
    """
    Loads the audio dataset by scanning for files and extracting track IDs.
    Handles nested directory structures like FMA dataset.

    Args:
        data_dir (str): Directory to scan for audio files. Defaults to RAW_DATA_DIR.

    Returns:
        Tuple[List[str], List[str]]: Tuple of (audio_file_paths, track_ids)
    """
    audio_files = get_audio_files(data_dir)
    track_ids = get_track_ids(audio_files)

    print(f"Found {len(audio_files)} audio files in {data_dir}")
    if len(audio_files) > 0:
        print(f"Sample files: {track_ids[:5]}...")
    return audio_files, track_ids


if __name__ == "__main__":
    # Example usage
    files, ids = load_audio_dataset()
    print("Sample files:")
    for f, i in zip(files[:5], ids[:5]):
        print(f"  {i}: {f}")
    if len(files) > 5:
        print(f"  ... and {len(files) - 5} more")
