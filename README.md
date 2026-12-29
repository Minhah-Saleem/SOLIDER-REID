# SOLIDER-REID — Reproduction and Benchmarking

A reproduction and evaluation study of the SOLIDER person re-identification framework using publicly available research datasets. This fork investigates whether separately fine-tuned SOLIDER checkpoints reproduce the reference model's retrieval performance and generalize to previously unseen camera viewpoints.

The underlying SOLIDER architecture and training framework are from [tinyvision/SOLIDER-REID](https://github.com/tinyvision/SOLIDER-REID), based on the source snapshot `8c08e1c3255e8e1e51e006bf189e52cc57b009ed`. This is a reproduction study, not an official SOLIDER release or a newly proposed network.

## Contributions

- Retraining SOLIDER Swin-Small and Swin-Base on Market-1501 using LUPerson-pretrained initialization.
- Evaluation of reproduced checkpoints with and without re-ranking.
- Controlled comparison of reproduced and official Swin-Small checkpoints.
- Zero-shot cross-dataset evaluation on AG-ReID.v2.
- Analysis of embedding compactness, cross-view identity separation, and feature diversity.
- Repeatable training, strict checkpoint loading, resumable feature extraction, and benchmark protocol tests.

## Methodology

```mermaid
flowchart LR
    A[LUPerson teacher checkpoint] --> B[SOLIDER Swin Transformer]
    B --> C[Market-1501 fine-tuning]
    C --> D[Fine-tuned ReID model]
    D --> E[Market-1501 retrieval]
    D --> F[AG-ReID.v2 cross-view retrieval]
    G[Official Market checkpoint] --> E
    G --> F
    E --> H[mAP and CMC]
    F --> H
    F --> I[Embedding analysis]
```

Person images are encoded into feature vectors using SOLIDER's semantic-controllable Swin backbone. Retrieval compares query and gallery features rather than predicting identities from a fixed classification head at evaluation time.

### Training profile

| Setting | Swin-Small / Swin-Base |
| --- | --- |
| Training dataset | Market-1501 |
| Initialization | SOLIDER LUPerson teacher |
| Input resolution | 384 × 128 (height × width) |
| Training epochs | 120 |
| Optimizer | SGD |
| Initial learning rate | 0.0002 |
| Warmup | 20 epochs |
| Training batch size | 64 |
| Instances per identity | 4 |
| Loss | Identity classification and triplet loss |
| Semantic weight | 0.2 |
| RGB normalization | Mean/std: 0.5 per channel |
| Feature dimension | 768 / 1024 |

Effective settings are available in the [Small configuration](configs/market/swin_small_market_reproduce.yml) and [Base configuration](configs/market/swin_base_market_reproduce.yml).

## Benchmark results

### Market-1501 reproduction

All values are percentages. The original Market-1501 evaluation split contains 3,368 queries and 15,913 valid gallery images.

| Model | Without re-ranking mAP / Rank-1 | With re-ranking mAP / Rank-1 |
| --- | ---: | ---: |
| SOLIDER Swin-Small (reproduced) | **93.40 / 96.44** | **95.45 / 96.56** |
| SOLIDER Swin-Base (reproduced) | 89.32 / 95.43 | 94.01 / 95.93 |
| SOLIDER Swin-Small (upstream reported) | 93.3 / 96.6 | 95.4 / 96.4 |
| SOLIDER Swin-Base (upstream reported) | 93.9 / 96.9 | 95.6 / 96.7 |

The Swin-Small reproduction closely matches the upstream benchmark. The Swin-Base run falls below the reported reference performance; the cause was not established. Re-ranking improves mAP in both reproduced runs.

Source: [local benchmark CSV](results/market_reproduction.csv) and the [upstream performance table](https://github.com/tinyvision/SOLIDER-REID#performance).

### Controlled Swin-Small checkpoint comparison

Two Market-1501-trained checkpoints evaluated using the same input resolution, normalized pre-BN FP32 embeddings and semantic weight 0.2, without re-ranking.

| Checkpoint | mAP | Rank-1 | Rank-5 |
| --- | ---: | ---: | ---: |
| Reproduced | 93.39% | 96.44% | 98.84% |
| Official | 93.36% | 96.59% | 98.78% |

The reproduced checkpoint matches the official model closely in both mAP and Rank-1. This controlled evaluation is recorded separately from the original training/evaluation benchmark above, which explains the small mAP rounding difference.

Source: [controlled benchmark CSV](results/market_small_comparison.csv).

### Cross-dataset generalization — AG-ReID.v2

Frozen Market-1501-trained Swin-Small checkpoints evaluated on AG-ReID.v2 without fine-tuning on AG-ReID.v2, re-ranking, or acceptance thresholds.

The public evaluation covers 808 test identities, 8,499 queries and 40,473 gallery images. Overall results are query-weighted across aerial-to-ground and ground-to-aerial directions.

| Evaluation direction | Reproduced mAP / Rank-1 | Official mAP / Rank-1 |
| --- | ---: | ---: |
| Overall | 39.16 / 52.01 | 39.68 / 52.31 |
| Aerial → Ground | 39.40 / 54.46 | 39.58 / 54.58 |
| Ground → Aerial | 38.91 / 49.43 | 39.79 / 49.94 |

The reproduced model remains competitive under cross-view domain shift. The official checkpoint has a slight retrieval advantage, especially when matching ground-view queries to aerial imagery.

Source: [direction-level results](results/agreid_retrieval.csv).

### Representation analysis

The public AG-ReID.v2 evaluation examines cosine distances in the original normalized feature space, not distances in a two-dimensional projection.

- The reproduced model produced tighter same-identity features for 767 of 808 evaluated identities (94.9%).
- The official checkpoint showed better scale-adjusted identity separation for 439 of 808 identities (54.3%).
- Centered effective feature rank on the sampled embeddings was comparable: 57.01 (reproduced) and 57.05 (official).

Tighter clusters alone do not establish stronger recognition: features from different identities must remain distinguishable. The findings are specific to these checkpoints and benchmark protocols.

Source: [aggregate feature diagnostics](results/agreid_feature_health.csv). The identity-level counts above are recorded observations from the supplied public-dataset analysis, not independently recalculated during packaging.

## Repository structure

```text
SOLIDER-REID/
├── config/                    # Default settings
├── configs/                   # Public benchmark configurations
├── datasets/                  # Dataset loading and sampling
├── model/                     # Upstream SOLIDER model and backbones
├── loss/                      # Training objectives
├── processor/                 # Training and inference loops
├── solver/                    # Optimizers and schedulers
├── utils/                     # Retrieval metrics and utilities
├── experiment/
│   ├── checkpoint_utils.py    # Strict model loading and cache validation
│   ├── agreid_v2_data.py       # Dataset parser and cross-view protocols
│   ├── compare_agreid_v2.py    # Feature extraction and checkpoint comparison
│   ├── agreid_v2_report.py     # Metrics and visualization generation
│   └── test_agreid_v2.py       # Known-answer protocol and metric tests
├── tools/
│   └── run_reproduction.py    # Market training/evaluation launcher
├── results/                   # Aggregate public-dataset results (CSV)
├── docs/
│   └── UPSTREAM_README.md     # Original SOLIDER documentation and citation
├── requirements-recorded.txt
├── sitecustomize.py
├── convert_model.py
├── train.py
├── test.py
├── LICENSE
└── README.md
```

## Setup

Use an NVIDIA CUDA-capable environment for training and feature extraction. The recorded setup used Python 3.11, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and timm 0.3.2. The [requirements snapshot](requirements-recorded.txt) records the experiment environment rather than a universally validated dependency lockfile.

Install compatible PyTorch and torchvision CUDA builds, then the remaining listed dependencies. The legacy timm compatibility shim in `sitecustomize.py` is retained; make the repository root available on the Python import path.

Linux/macOS shell syntax (training requires a supported NVIDIA CUDA environment):

```bash
export PYTHONPATH="$PWD:$PWD/experiment${PYTHONPATH:+:$PYTHONPATH}"
```

Windows PowerShell:

```powershell
$env:PYTHONPATH = (Get-Location).Path + [IO.Path]::PathSeparator + (Join-Path (Get-Location) 'experiment')
```

### Data and checkpoints

Obtain authorized copies of the public datasets from their original providers:
- [Market-1501](http://www.liangzheng.org/Project/project_reid.html)
- [AG-ReID.v2](https://github.com/huynguyen792/AG-ReID.v2)

Expected parent data directory:

```text
data/
├── market1501/
│   ├── bounding_box_train/
│   ├── query/
│   └── bounding_box_test/
└── AG-ReID.v2/
    ├── query/
    └── gallery/
```

The AG scanner checks the identity labels and expected full benchmark counts. Point `--data-root` to your extracted dataset if the path differs.

Get SOLIDER pretrained teachers from [the original SOLIDER project](https://github.com/tinyvision/SOLIDER). The original Market-trained Swin-Small checkpoint is linked in the [upstream performance table](https://github.com/tinyvision/SOLIDER-REID#performance).

Use the supplied `convert_model.py` to extract the teacher state where necessary. **Weights and dataset images are not distributed here.** Supply your own trusted checkpoints or retrain them.

## Reproduce Market-1501 training

Inspect the effective configuration without starting training:

```bash
python tools/run_reproduction.py train --variant small_market --dry-run
python tools/run_reproduction.py train --variant base_market --dry-run
```

Train each backbone separately:

```bash
python tools/run_reproduction.py train --variant small_market --data-root data --teacher weights/solider_luperson_swin_small_teacher_init.pth
python tools/run_reproduction.py train --variant base_market --data-root data --teacher weights/solider_luperson_swin_base_teacher_init.pth
```

Set `--workers 0` if multiprocessing causes data-loader problems. The launcher records the effective configuration and input checkpoint hash, and writes final weights under a timestamped `log/` directory.

## Evaluate Market-1501

Replace the example path with your trained checkpoint. Use `base_market` for a Swin-Base checkpoint.

```bash
python tools/run_reproduction.py evaluate --variant small_market --weights weights/new_trained/transformer_120.pth
python tools/run_reproduction.py evaluate --variant small_market --weights weights/new_trained/transformer_120.pth --reranking
```

Evaluation checks all checkpoint tensors strictly and records mAP, Rank-1, Rank-5, Rank-10 and checkpoint load metadata in `metrics.json`. Re-ranking can require significantly more memory.

## Evaluate cross-dataset generalization

Compare two Market-trained Swin-Small checkpoints on AG-ReID.v2:

```bash
python experiment/compare_agreid_v2.py inspect --data-root data/AG-ReID.v2 --local-weights weights/new_trained/transformer_120.pth --official-weights weights/official_swin_small_market.pth

python experiment/compare_agreid_v2.py run --data-root data/AG-ReID.v2 --local-weights weights/new_trained/transformer_120.pth --official-weights weights/official_swin_small_market.pth --output-dir log/agreid_comparison
```

This workflow preserves the full AG identity label, uses strict checkpoint loading, caches normalized embeddings, and computes retrieval metrics and identity-level diagnostics. Run `--help` for additional options.

Resume an interrupted extraction or regenerate a report from a completed cache:

```bash
python experiment/compare_agreid_v2.py resume --output-dir log/agreid_comparison
python experiment/compare_agreid_v2.py report --output-dir log/agreid_comparison
```

Run the protocol tests:

```bash
python -m unittest discover -s experiment -p test_agreid_v2.py
```

## Limitations and reproducibility

- Historical benchmark values are retained from the supplied experiment records, not obtained from a fresh GPU run during packaging.
- The Swin-Base result does not fully reproduce the upstream benchmark.
- Cross-view recognition remains challenging on unseen viewpoints.
- Results are retrieval metrics, not calibrated real-world identity acceptance rates.
- This release contains only aggregate benchmark results, model source and the selected public-dataset workflows. Dataset images, weights and generated feature caches must be supplied locally.
- All Python sources passed syntax compilation and the 10 AG-ReID.v2 known-answer tests passed during packaging. Full training and GPU inference were not rerun.

## Acknowledgements and citation

This work builds on [SOLIDER](https://github.com/tinyvision/SOLIDER), [SOLIDER-REID](https://github.com/tinyvision/SOLIDER-REID) and [TransReID](https://github.com/damo-cv/TransReID). The model architecture and upstream algorithms are credited to their original authors.

```bibtex
@inproceedings{chen2023beyond,
  title={Beyond Appearance: a Semantic Controllable Self-Supervised Learning Framework for Human-Centric Visual Tasks},
  author={Weihua Chen and Xianzhe Xu and Jian Jia and Hao Luo and Yaohua Wang and Fan Wang and Rong Jin and Xiuyu Sun},
  booktitle={The IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2023}
}
```

See the [archived upstream README](docs/UPSTREAM_README.md) for original benchmark details and checkpoint links, and [LICENSE](LICENSE) for the retained upstream copyright and license. Datasets and model checkpoints are governed by their respective distribution terms.
