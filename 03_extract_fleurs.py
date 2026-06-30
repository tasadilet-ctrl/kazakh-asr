#!/usr/bin/env python3
"""
Step 2b: Extract FLEURS audio from Arrow files to WAV on disk,
then update the Arrow files to point to the new WAV paths.

Usage:
    python 02b_extract_fleurs.py \
        --fleurs-dir ~/srp/data/fleurs \
        --output-dir ~/srp/data/fleurs_raw
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import load_from_disk
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

FLEURS_LANGS = ["kk_kz", "en_us", "ru_ru"]
SPLITS = ["train", "validation", "test"]


def extract_fleurs(fleurs_dir, output_dir):
    """Extract audio from FLEURS Arrow files to WAV, update paths."""
    output_dir = Path(output_dir)

    for lang_code in FLEURS_LANGS:
        fleurs_path = Path(fleurs_dir) / lang_code
        if not fleurs_path.exists():
            log.warning(f"FLEURS {lang_code} not found at {fleurs_path}")
            continue

        log.info(f"Loading FLEURS {lang_code}...")
        ds = load_from_disk(str(fleurs_path))

        for split_name in SPLITS:
            if split_name not in ds:
                log.info(f"  {split_name}: not found, skipping")
                continue

            split_data = ds[split_name]
            log.info(f"  {split_name}: {len(split_data)} samples")

            # Create output directory
            split_out = output_dir / lang_code / split_name
            split_out.mkdir(parents=True, exist_ok=True)

            # Extract audio and build new paths
            new_paths = []
            extracted_count = 0

            for i, row in enumerate(tqdm(split_data, desc=f"    {lang_code} {split_name}")):
                audio_obj = row["audio"]
                if not isinstance(audio_obj, dict):
                    log.warning(f"  Row {i}: audio not a dict")
                    new_paths.append("")
                    continue

                array = audio_obj.get("array", None)
                if array is None:
                    log.warning(f"  Row {i}: no array")
                    new_paths.append("")
                    continue

                audio_arr = np.asarray(array)
                if len(audio_arr.shape) > 1:
                    audio_arr = audio_arr.mean(axis=1)

                # Normalize to float32
                if audio_arr.dtype == np.int16:
                    audio_arr = audio_arr.astype(np.float32) / 32768.0
                elif audio_arr.dtype == np.int32:
                    audio_arr = audio_arr.astype(np.float32) / 2147483648.0
                elif audio_arr.dtype != np.float32:
                    audio_arr = audio_arr.astype(np.float32)

                sample_rate = audio_obj.get("sampling_rate", 16000)

                # Save as WAV
                wav_filename = f"audio_{i:06d}.wav"
                wav_path = split_out / wav_filename
                sf.write(str(wav_path), audio_arr, sample_rate,
                         format="WAV", subtype="PCM_16")

                new_paths.append(str(wav_path))
                extracted_count += 1

            # Update the audio path in the dataset
            split_data = split_data.add_column("_wav_path", new_paths)

            # Save updated dataset back to arrow format
            new_path = output_dir / lang_code / split_name / "_updated"
            new_path.mkdir(parents=True, exist_ok=True)
            split_data.save_to_disk(str(new_path))

            log.info(f"  Extracted {extracted_count}/{len(split_data)} samples -> {split_out}")
            log.info(f"  Updated Arrow files -> {new_path}")

    log.info("FLEURS extraction complete.")
    log.info("Now run converter with --fleurs-dir pointing to the updated directory.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fleurs-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    extract_fleurs(args.fleurs_dir, args.output_dir)


if __name__ == "__main__":
    main()
