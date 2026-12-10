# Audio embedding comparison

The audited source contains the PCA implementation and documents a proposed spectrogram autoencoder. It has no runnable spectrogram autoencoder or checkpoint. This harness adds a reproducible shallow autoencoder baseline over existing audio features. It also accepts embeddings produced separately by the eventual spectrogram autoencoder or a pretrained model.

For a smoke test, run `python -m benchmarks.make_smoke_dataset /tmp/eigen-smoke` and compare `/tmp/eigen-smoke/tracks.csv` with `--k 1`. These generated waveforms exercise the code path. Use Python 3.12 with the repository requirements. Run from the repository root and record `python -m pip freeze`, the commit, the manifest digest, and any embedding model revision and preprocessing details.

```sh
python -m benchmarks.compare /path/to/tracks.csv --k 5 --dimension 16
python -m benchmarks.compare /path/to/tracks.csv --embedding mert=/path/to/mert.npz
```

CSV columns are `id,audio,artist,genre,split,license,source,attribution`. Audio paths may be relative to the manifest. Use stable artist and track IDs, artist-disjoint train and test groups, and genres with cross-artist matches in the test set. Scan for duplicate recordings across splits. Keep a hashed manifest and preserve track attribution. The runner allows CC0, CC BY 3.0, and CC BY 4.0. Check the original track's license before assigning a value. An allowlisted label alone does not establish provenance.

Use the [FMA dataset and its per-track terms](https://github.com/mdeff/fma) as a candidate subset. FMA metadata licensing and individual tracks have separate terms. Include only tracks with positively identified eligible licenses and retain attribution and source links. Keep audio and model weights out of Git. Generated waveforms can verify the pipeline without third-party assets. A representative music run is needed before drawing quality conclusions.

For a small real-music smoke run, use [FreeTZAN](https://huggingface.co/datasets/gclef-cmu/freetzan), an FMA-derived set with track-level terms and artist-disjoint splits. Its preparation script pins the dataset revision, keeps only exact eligible license URLs, verifies the upstream checksums, and preserves credits and license URLs in the manifest. The restricted sample leaves very few eligible test queries. Treat it as a pipeline check.

```sh
python -m benchmarks.prepare_freetzan /tmp/eigen-freetzan
python -m benchmarks.compare /tmp/eigen-freetzan/tracks.csv --k 1
```

| Candidate | Comparison |
| --- | --- |
| PCA | Existing standardized features and linear dimensionality reduction fitted on train only |
| Feature autoencoder | Fixed-seed tanh bottleneck on the same standardized features with train-only fitting |
| [MERT](https://arxiv.org/abs/2306.00107) | Music-specific self-supervised representation. Pin the exact checkpoint, layer and time pooling. Review model-weight terms separately. |
| [CLAP](https://arxiv.org/abs/2206.04769) | Contrastive audio/text baseline. Pin the exact audio encoder checkpoint and crop strategy. Check checkpoint terms and pretraining overlap. |

External NPZ files contain Unicode `track_ids` and numeric `vectors`. The runner joins by ID and disallows pickle. Use the same clips and split for each model. Report genre-proxy macro Recall@K and HitRate@K, test query coverage and dimensions. Cross-artist genre agreement is a proxy. Evaluate labeled similarity pairs, extraction speed, search latency, memory and index size before replacing the default.
