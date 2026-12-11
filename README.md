# PPG-age

[Commun. Med. 2025] [Artificial intelligence-derived photoplethysmography age as a digital biomarker for cardiovascular health](https://doi.org/10.1038/s43856-025-01188-9)

Wearable devices can measure tiny changes in blood flow using light. We developed a computer method that turns this information into a measure called "PPG age", which shows how old the blood vessels appear. In our study of over 200,000 people, those with a PPG age much higher than their actual age were more likely to develop heart problems, such as coronary heart disease. People with a younger PPG age had lower risks. Tracking changes in this measure over time also provided useful clues about future health. Because it works with simple wearable sensors, this approach could support large-scale heart health screening and personalized prevention in everyday life.

![43856_2025_1188_Fig1_HTML](https://github.com/user-attachments/assets/3109eda6-e6f7-466d-ad14-ee0253841c65)

This repository provides the PyTorch training codebase for **AI-PPG age**, built on `Net1D` (a 1D convolutional neural network with residual and squeeze-and-excitation blocks) and `Dist Loss` (distribution-aware regression loss).

## Repository Layout

| Path | Description |
| --- | --- |
| `src/ppg_age/models/net1d.py` | `Net1D` architecture |
| `src/ppg_age/losses/` | `DistLoss`, KDE label-distribution utilities, and differentiable sorting (`fast_soft_sort`) |
| `src/ppg_age/data/` | `PPGAgeDB` dataset and PPG waveform parsing / z-score normalization |
| `src/ppg_age/utils.py` | Logging, checkpointing, and metric helpers |
| `configs/net1d_ppg_age.yaml` | Default four-stage `Net1D` configuration |
| `scripts/train.py` | Training entrypoint (`Net1D` + `Dist Loss`) |

## Installation

Python 3.9+ is required (developed with Python 3.11 and PyTorch 2.3.1):

```bash
python -m pip install -e .
```

## Input Data Format

`scripts/train.py` reads a single CSV file passed via `--csv-path` with the following columns:

| Column | Type | Description |
| --- | --- | --- |
| `eid` | `str` | Unique sample identifier |
| `Age` | `float` | Chronological age in years (training target) |
| `PPG` | `str` | Pipe-delimited single-beat PPG waveform encoded as `index,value\|index,value\|...\|` (terminated with `\|`) |
| `split` | `str` | Participant-level split: `train` and `valid` are required (`test` rows are ignored during training) |

- Each row stores one averaged single-cycle PPG waveform (e.g., 100 discrete points per beat). All waveforms within a batch must have the same length, and the same participant should not appear across splits.
- Example CSV (shortened to 3 points for illustration):

```csv
eid,Age,PPG,split
sample_a,52.0,"0,-1.42|1,-1.35|2,-1.10|",train
sample_b,64.0,"0,-1.38|1,-1.29|2,-1.02|",valid
```

- `PPGAgeDB` parses each waveform into a `float32` tensor of shape `(1, L)` and applies per-waveform z-score normalization `(x - mean(x)) / (std(x) + 1e-8)`.

## Model Training

By default, `scripts/train.py` uses `configs/net1d_ppg_age.yaml`, MAE + Dist Loss (`--loss-weight 1.0`, `--bw-method 0.5`), Adam (`--lr 3e-3`), cosine annealing per epoch, `--batch-size 2048`, and `--epochs 20`:

```bash
python scripts/train.py \
  --csv-path /path/to/dataset.csv \
  --output-dir checkpoints/net1d \
  --epochs 20
```

- Outputs written to `--output-dir` (default: `checkpoints/net1d`): `ckpt.pth.tar`, `ckpt.best.pth.tar`, and `training.log`.
- Use `--overwrite` to replace existing artifacts or `--resume path/to/ckpt.pth.tar` to continue training.
- Run `python scripts/train.py --help` for all options.

## Data Availability

This study used data from the UK Biobank. Access to UK Biobank data is not publicly available and requires an application. Data are provided to approved researchers worldwide (https://www.ukbiobank.ac.uk/). The PulseDB dataset is publicly available at https://github.com/pulselabteam/PulseDB. Access to the MIMIC-III Clinical Database requires completion of the Collaborative Institutional Training Initiative course and approval from PhysioNet (https://physionet.org/content/mimiciii/1.4).

## Code & Pretrained Weights

- Model configuration and pretrained weights: [Ngks03/PPG-VascularAge](https://huggingface.co/Ngks03/PPG-VascularAge)
- Standalone Dist Loss implementation: [Ngk03/Dist-Loss](https://github.com/Ngk03/Dist-Loss)

## License

- This repository is released under the [MIT License](LICENSE).
- `Net1D` retains its [Apache 2.0 License](src/ppg_age/models/LICENSE) from [hsd1503/resnet1d](https://github.com/hsd1503/resnet1d).
- Differentiable sorting operators retain Google Research's [Apache 2.0 License](src/ppg_age/losses/fast_soft_sort/LICENSE) and bundled isotonic regression [BSD 3-Clause License](src/ppg_age/losses/fast_soft_sort/third_party/LICENSE) ([google-research/fast-soft-sort](https://github.com/google-research/fast-soft-sort)).

## Citation

```bibtex
@article{nie2025ppgage,
  title   = {Artificial intelligence-derived photoplethysmography age as a digital biomarker for cardiovascular health},
  author  = {Nie, Guangkun and Zhao, Qinghao and Tang, Gongzheng and Li, Yaxin and Hong, Shenda},
  journal = {Communications Medicine},
  year    = {2025},
  volume  = {5},
  number  = {1},
  pages   = {481},
  doi     = {10.1038/s43856-025-01188-9}
}
```
