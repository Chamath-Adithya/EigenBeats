#!/usr/bin/env python3
"""
Script to create sample audio files for testing EigenBeats.
Generates synthetic audio with different characteristics.
"""

import numpy as np
from pydub import AudioSegment
from pydub.generators import Sine, Square, Triangle, Sawtooth, WhiteNoise
import os

# Ensure data/raw directory exists
os.makedirs('data/raw', exist_ok=True)

def create_tone_wave(frequency, duration_ms=30000, sample_rate=22050):
    """Create a sine wave tone."""
    return Sine(frequency).to_audio_segment(duration=duration_ms, volume=-10)

def create_sample_audio():
    """Create sample audio files for testing."""

    samples = [
        {
            'name': 'sample_001',
            'description': 'Low frequency bass tone (60Hz)',
            'generator': lambda: create_tone_wave(60)
        },
        {
            'name': 'sample_002',
            'description': 'Mid frequency guitar-like tone (220Hz)',
            'generator': lambda: create_tone_wave(220)
        },
        {
            'name': 'sample_003',
            'description': 'High frequency treble tone (1000Hz)',
            'generator': lambda: create_tone_wave(1000)
        },
        {
            'name': 'sample_004',
            'description': 'Very high frequency (5000Hz)',
            'generator': lambda: create_tone_wave(5000)
        },
        {
            'name': 'sample_005',
            'description': 'Square wave (220Hz)',
            'generator': lambda: Square(220).to_audio_segment(duration=30000, volume=-10)
        },
        {
            'name': 'sample_006',
            'description': 'Triangle wave (220Hz)',
            'generator': lambda: Triangle(220).to_audio_segment(duration=30000, volume=-10)
        },
        {
            'name': 'sample_007',
            'description': 'Sawtooth wave (220Hz)',
            'generator': lambda: Sawtooth(220).to_audio_segment(duration=30000, volume=-10)
        },
        {
            'name': 'sample_008',
            'description': 'White noise',
            'generator': lambda: WhiteNoise().to_audio_segment(duration=30000, volume=-20)
        },
        {
            'name': 'sample_009',
            'description': 'Chord-like (multiple frequencies)',
            'generator': lambda: (
                create_tone_wave(220) +
                create_tone_wave(330) +
                create_tone_wave(440)
            ).apply_gain(-15)
        },
        {
            'name': 'sample_010',
            'description': 'Similar to sample_002 but slightly different (220Hz + 10Hz)',
            'generator': lambda: create_tone_wave(230)
        }
    ]

    print("Creating sample audio files for EigenBeats testing...")
    print("=" * 50)

    for sample in samples:
        filename = f"{sample['name']}.wav"
        filepath = os.path.join('data/raw', filename)

        print(f"Creating {filename}: {sample['description']}")

        # Generate audio
        audio = sample['generator']()

        # Export as WAV
        audio.export(filepath, format='wav')

        print(f"  ✓ Saved to {filepath}")
        print(f"  Duration: {len(audio)/1000:.1f}s, Sample rate: {audio.frame_rate}Hz")
        print()

    print("Sample audio creation complete!")
    print(f"Created {len(samples)} audio files in data/raw/")
    print("\nYou can now run:")
    print("  python src/process_features.py")
    print("  python src/models/train_pca.py")
    print("  python src/query.py --track_id sample_001")

if __name__ == "__main__":
    create_sample_audio()
