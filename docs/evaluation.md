# Retrieval evaluation

## Dataset and relevance

Karol J. Piczak's [ESC-10 subset](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6) has 400 five-second environmental clips across 10 balanced classes. The subset is CC BY 3.0. The larger ESC-50 collection is CC BY-NC 3.0. For clip authors, original Freesound links and source terms, use the [upstream attribution file](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE). Cite [Piczak 2015](https://doi.org/10.1145/2733373.2806390). The evaluation fetches 400 WAV files plus metadata and attribution. The package and demo contain no dataset recordings or model checkpoints.

For each of the five official folds, retrieve using 80 held-out queries against the other 320 clips. Validate that Freesound source IDs are disjoint across each query/reference split. Fit scaling, PCA and the autoencoder on the reference clips only. Use 16 PCA and autoencoder dimensions and seed 42. The YAMNet encoder, when selected, is frozen and averages its 1,024-dimensional patch embeddings. It receives resampled 16 kHz mono audio. Its pretraining corpus has no verified exclusion of all ESC-10 originals or near duplicates, so its comparison is exploratory.

A reference is relevant if its published class matches the query class. Precision@10 is the fraction of the ten retrieved clips that are relevant. Recall@10 is the fraction of the 32 relevant reference clips retrieved. Report macro averages across the 400 queries. Class labels provide a coarse proxy for acoustic similarity, and the two metrics are proportional here because each query has 32 relevant references. The data cannot establish performance on songs, preference, genre, or near-duplicate detection. The procedure did not tune on fold scores. It does not estimate uncertainty and cannot rule out reposted audio across different source IDs.

## Reproduction

```sh
python -m pip install -c docs/benchmark-constraints.txt .
python scripts/fetch_esc10.py /path/to/esc10
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 eigenbeats-benchmark /path/to/esc10
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m src.index_benchmark
```

Optional YAMNet run on Linux with Python 3.12. Download code and weights separately. Put the upstream source directory on the module search path only for this command.

```sh
python -m pip install tensorflow-cpu==2.20.0
python -m pip install --no-deps tf-keras==2.20.1
mkdir -p upstream-yamnet
revision=bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd
for file in yamnet.py features.py params.py; do
  curl -fL "https://raw.githubusercontent.com/tensorflow/models/$revision/research/audioset/yamnet/$file" -o "upstream-yamnet/$file"
done
curl -fL https://storage.googleapis.com/audioset/yamnet.h5 -o yamnet.h5
PYTHONPATH=upstream-yamnet OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=1 \
  eigenbeats-benchmark /path/to/esc10 --method yamnet --yamnet-weights yamnet.h5
```

The adapter checks the weight file's SHA-256 before loading. Feature wall time includes decoding, resampling and feature computation. Initial library imports and initialization can contribute to that timing. YAMNet model construction is outside the feature timer. Warm query latency excludes audio decoding and feature extraction. Fit time includes index creation. Vector bytes exclude IDs and model state. Peak RSS is process-wide on Linux, including libraries and temporary arrays.

## Model and asset terms

| Candidate | Code | Checkpoint | Training data and implications |
| --- | --- | --- | --- |
| Google YAMNet | [TensorFlow Models Apache 2.0](https://github.com/tensorflow/models/blob/master/LICENSE) | [Google's Apache 2.0 release](https://www.kaggle.com/models/google/yamnet/tensorFlow2/yamnet/1?tfhub-redirect=true) and linked original Model Garden weights | [AudioSet](https://research.google.com/audioset/download.html) publishes annotations under CC BY 4.0 and the ontology under CC BY-SA 4.0. Underlying YouTube media carry their own rights. YAMNet is suited to a general sound comparison. |
| LAION CLAP | [Upstream repository CC0](https://github.com/LAION-AI/CLAP/blob/main/LICENSE) | [larger_clap_general Apache 2.0](https://huggingface.co/laion/larger_clap_general). Terms need checking per checkpoint. | [Audio dataset collection](https://github.com/LAION-AI/audio-dataset/blob/main/data_collection/README.md) spans several sources and includes restricted data. Upstream also documents an ESC-50 training recipe. Verify exact checkpoint lineage and overlap before claiming clean held-out performance. |
| MERT v1 95M | [Upstream Apache 2.0](https://github.com/yizhilll/MERT/blob/main/LICENSE) | [CC BY-NC 4.0 model card](https://huggingface.co/m-a-p/MERT-v1-95M) | [Authors describe separate public and larger training variants](https://github.com/yizhilll/MERT). Track-level use and redistribution rights for the larger corpus remain unverified. MERT is a candidate for a music-specific research benchmark under its terms. |

[Recent audio-language representation research](https://arxiv.org/abs/2511.16757) compares contrastive and captioning objectives across domains. [M2D2](https://arxiv.org/abs/2503.22104) explores broader representations beyond contrastive audio-language pretraining. These studies motivate testing on the intended domain with a fixed split. Their reported tasks and scores differ from this retrieval protocol.

Demo WAVs are generated from sine waves and simple harmonics at launch. They contain no sampled or third-party recordings and require no audio attribution from ESC-10 or any model provider. The package ships the generator and HTML. Code licensing is a separate maintainer decision. The earlier repository artwork and PDF are excluded from the package and have not been cleared for promotional redistribution.

## Reference results

Measured on Linux x86-64, AMD Ryzen 7 7435HS, Python 3.12.3, with the constraints and thread settings above. Baselines shared one extraction pass (4.22 s, 244.3 MiB process peak RSS). The separate YAMNet process spent 53.14 s extracting and reached 768.6 MiB peak RSS.

| Representation | Precision@10 | Recall@10 | Fit and index over five folds | Warm query p50 / p95 | Vector bytes per fold |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standardized MFCC/chroma | 51.75% | 16.17% | 0.0041 s | 0.094 / 0.112 ms | 81,920 |
| PCA, 16 dimensions | 52.57% | 16.43% | 0.0112 s | 0.143 / 0.182 ms | 20,480 |
| Autoencoder, 16 dimensions | 53.95% | 16.86% | 1.2047 s | 0.097 / 0.131 ms | 20,480 |
| Frozen YAMNet, mean pooled | 88.80% | 27.75% | 0.0050 s | 0.051 / 0.064 ms | 1,310,720 |

The YAMNet warm query uses a precomputed embedding and its timing excludes network inference. The local feature methods include transform time in their query timing. Frozen YAMNet ranked highest under ESC-10 class relevance. PCA remains the CLI default for its compact vectors, local dependencies, and quick fit. A dedicated music dataset and overlap audit would be needed to choose a pretrained default.

A separate synthetic workload measured 100,000 seeded normal random vectors of width 64 and 200 existing-ID queries at k=10. The exact index built in 0.036 s, queried at 1.11 ms p50 and 1.30 ms p95, and held 25.6 MB of vectors. The process peaked at 97.1 MiB RSS. This workload measures indexing and search only.
