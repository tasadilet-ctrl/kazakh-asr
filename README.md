# Kazakh ASR Fine-tuning with omniASR CTC 300M

Fine-tuned Meta's omniASR CTC 300M model on Kazakh speech data (KSC2 + FLEURS).

🤗 **Model on Hugging Face**: [Adlllord/kazakh-omniASR-CTC-300M](https://huggingface.co/Adlllord/kazakh-omniASR-CTC-300M)

## Dataset
- **KSC2**: 157 parquet files (Kazakh Cyrillic)
- **FLEURS**: 9 parquet files (Kazakh, English, Russian)
- **Total**: 166 parquet files in hive-partitioned format

## Training Results (20,000 steps)

| Step  | CTC Loss | WER    | UER    |
|-------|----------|--------|--------|
| 13000 | 24.30    | 22.56% | 5.66%  |
| 15000 | 24.03    | 22.29% | 5.57%  |
| 17000 | 23.77    | 21.98% | 5.50%  |
| 19000 | 23.65    | 21.93% | 5.47%  |
| 20000 | 23.76    | 21.88% | 5.47%  |

## Evaluation on FLEURS Test Sets

| Language  | Samples | WER     | CER     |
|-----------|---------|---------|---------|
| Kazakh    | 856     | 16.42%  | 3.45%   |
| English   | 647     | 21.47%  | 7.13%   |
| Russian   | 775     | 28.51%  | 5.87%   |

The fine-tuned model performs best on Kazakh (its primary training language). English and Russian results reflect the base omniASR capabilities without fine-tuning on those languages.

## Project Structure

```
~/srp/
├── project/                    # ← All project files (shareable)
│   ├── 00_run_all.sh           # Master script — runs all steps
│   ├── 01_download_data.py     # Download KSC2 + FLEURS
│   ├── 02_convert_ksc2.py      # KSC2 FLAC → parquet
│   ├── 03_extract_fleurs.py    # Extract FLEURS WAVs from Arrow
│   ├── 04_convert_fleurs.py    # FLEURS WAV → parquet
│   ├── 05_dataset.yaml         # Fairseq2 dataset card
│   ├── 06_train.yaml           # Training config
│   ├── 07_train.sh             # Launch training
│   ├── 08_evaluate.py          # WER/CER evaluation
│   ├── README.md               # This file
│   └── requirements.txt        # Python dependencies
├── data/                       # All data (raw + processed)
│   ├── dataset/version=0/      # Hive-partitioned parquet files
│   ├── fleurs/                 # Raw FLEURS Arrow IPC files
│   ├── fleurs_raw/             # Extracted FLEURS WAV files
│   └── ksc2_extracted/         # Extracted KSC2 FLAC files
├── assets/                     # Fairseq2 asset registry
│   └── cards/datasets/
│       └── kazakh_asr_dataset.yaml
├── output/                     # Training checkpoints + logs
├── .venv/                      # Python virtual environment
└── omnilingual-asr/            # Cloned fairseq2 recipe repo
```

## Quick Start

```bash
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash project/00_run_all.sh
```

## Requirements
- Python 3.12
- fairseq2 0.6
- PyTorch 2.8+
- NVIDIA GPU (95 GB VRAM recommended)
