# EigenBeats

EigenBeats finds acoustically similar audio clips in a local collection. It indexes audio using pooled MFCC and chroma features and ranks by cosine similarity. The benchmark compares standardized features, PCA, a small autoencoder, and an optional pretrained environmental audio encoder.

## Try the listening demo

Use Python 3.11 or 3.12. From the repository checkout, install the
experimental candidate into a local virtual environment.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
eigenbeats demo
```

Open [the local demo](http://127.0.0.1:8000). Choose a reference tone with the select control and use the audio players to hear the matches. Audio starts on request. The local server generates six synthetic clips and publishes the ranked results from the same Python index used by the CLI. It uses loopback and accepts no uploads. Stop it with Ctrl+C.

## Search your audio

```sh
eigenbeats build ./my-audio ./catalog.npz --method pca
eigenbeats query ./catalog.npz 'album/track.wav' -k 5
```

IDs are case-sensitive, slash-separated paths relative to the input folder, including the extension. Build needs at least two differing recordings. WAV and FLAC work through libsndfile. Other recognized extensions depend on installed decoders. Queries return JSON with cosine scores on a −1 to 1 scale. Rerun build when the catalog changes. The interface queries indexed recordings by ID. Python also supports an external vector in the fitted embedding space.

```python
from src.cli import build_index
from src.index import CosineIndex
from pathlib import Path

index = build_index(Path("my-audio"), "pca")
index.save("catalog.npz")
matches = CosineIndex.load("catalog.npz").neighbors("album/track.wav", k=5)
```

The index stores vectors and IDs together in one atomically replaced NumPy archive. Search is exact, excludes the query ID, and resolves score ties in index order.

## Reproduce the evaluation

See [protocol, permissions, commands and results](docs/evaluation.md). The recordings come from ESC-10 and the relevance labels are environmental sound classes. A genre, artist, or perceptual music similarity claim needs its own evaluation.

## Development and release checks

```sh
python -m pip install . build twine
MPLBACKEND=Agg python -m unittest discover -s tests -v
python -m build
python -m twine check --strict dist/*
```

The earlier `python -m src.process_features`, `python -m src.models.train_pca`, and `python -m src.query` commands remain available for source checkouts. Their feature/model pickle files are trusted local artifacts. Re-extract and retrain when rebuilding an older catalog because the upgraded extractor uses fixed chroma tuning. Historical design notes are kept in [plan.md](plan.md). The implemented autoencoder encodes pooled features with one hidden layer. The spectrogram convolutional model in the historical plan remains a research design.

[Version 0.2.0](CHANGELOG.md) is an experimental package candidate. The
planned Apache-2.0 grant for first-party code is pending rights clearance.
The wheel and source archive omit the tracked report and artwork, model weights,
and recordings. The optional MERT checkpoint has separate noncommercial terms.

The [FreeTZAN music benchmark](benchmarks/README.md) documents an artist-disjoint, track-attributed smoke run. Two of six test
tracks had cross-artist genre matches. Those two queries exercise the comparison
pipeline and are too few to rank retrieval methods.

## License

First-party code and documentation are licensed under [Apache-2.0](LICENSE). See the [license scope](LICENSE-SCOPE.md) and [third-party materials](THIRD_PARTY_NOTICES.md).
