#!/usr/bin/env python3
"""
Step 2: Convert KSC2 to parquet to hive-partitioned parquet format.

Produces:
    <output>/version=0/
    ├── corpus=ksc2/split=train/language=kaz_Cyrl/part-*.parquet
    ├── corpus=ksc2/split=dev/language=kaz_Cyrl/part-*.parquet
    └── corpus=fleurs/split=train/language=kaz_Cyrl/part-*.parquet
    └── corpus=fleurs/split=dev/language=kaz_Cyrl/part-*.parquet

Schema: text (string), audio_bytes (list<int8>), audio_size (int64)
Partition columns (corpus/split/language) are in folder names, not in files.

Usage:
    python 02_convert_ksc2.py \\
        --ksc2-dir ~/srp/data/ksc2_extracted \\
        --fleurs-dir ~/srp/data/fleurs \\
        --output-dir ~/srp/data/dataset
"""

import argparse
import io
import logging
import os
import sys
from pathlib import Path

import librosa
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

TARGET_SR = 16000
ROWS_PER_PART = 4000
ROW_GROUP_SIZE = 100

FLEURS_LANG_MAP = {
    "kk_kz": "kaz_Cyrl",
    "en_us": "eng_Latn",
    "ru_ru": "rus_Cyrl",
}

PARQUET_SCHEMA = pa.schema([
    pa.field("text", pa.string()),
    pa.field("audio_bytes", pa.list_(pa.int8())),
    pa.field("audio_size", pa.int64()),
])


def load_flac_direct(flac_path):
    """Fast path: if already 16kHz mono FLAC, read bytes directly."""
    waveform, sr = sf.read(str(flac_path))
    if len(waveform.shape) > 1 or sr != TARGET_SR:
        return None
    with open(str(flac_path), "rb") as f:
        raw = f.read()
    return np.frombuffer(raw, dtype=np.int8), len(waveform)


def process_audio(audio_path):
    """Load audio, resample if needed, encode as FLAC, return (int8_array, sample_count)."""
    result = load_flac_direct(audio_path)
    if result is not None:
        return result

    waveform, sr = sf.read(str(audio_path))
    if len(waveform.shape) > 1:
        waveform = waveform.mean(axis=1)
    if sr != TARGET_SR:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=TARGET_SR)

    buf = io.BytesIO()
    sf.write(buf, waveform, TARGET_SR, format="FLAC", subtype="PCM_16")
    flac_bytes = buf.getvalue()
    return np.frombuffer(flac_bytes, dtype=np.int8), len(waveform)


def write_parquet_batch(texts, audio_bytes_list, audio_sizes, output_path):
    """Write a batch to a parquet file."""
    table = pa.table({
        "text": pa.array(texts, type=pa.string()),
        "audio_bytes": pa.array(audio_bytes_list, type=pa.list_(pa.int8())),
        "audio_size": pa.array(audio_sizes, type=pa.int64()),
    }, schema=PARQUET_SCHEMA)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pq.write_table(table, output_path, row_group_size=ROW_GROUP_SIZE, compression="SNAPPY")
    return len(texts)


def discover_ksc2_structure(ksc2_dir):
    """Find KSC2 files: <root>/<subdir>/Train|Dev|Test/<domain>/*.flac + *.txt"""
    ksc2_dir = Path(ksc2_dir)
    split_map = {"train": "train", "dev": "dev", "test": "dev"}
    all_pairs = []

    for top in sorted(ksc2_dir.iterdir()):
        if not top.is_dir():
            continue
        for split_dir in sorted(top.iterdir()):
            if not split_dir.is_dir():
                continue
            raw_split = split_map.get(split_dir.name.lower())
            if not raw_split:
                continue

            # Direct .flac in split dir
            for flac in sorted(split_dir.glob("*.flac")):
                txt = flac.with_suffix(".txt")
                if txt.exists():
                    all_pairs.append((str(flac), str(txt), raw_split))

            # .flac in domain subdirs
            for domain_dir in sorted(split_dir.iterdir()):
                if not domain_dir.is_dir():
                    continue
                for flac in sorted(domain_dir.glob("*.flac")):
                    txt = flac.with_suffix(".txt")
                    if txt.exists():
                        all_pairs.append((str(flac), str(txt), raw_split))

    if all_pairs:
        log.info(f"Found {len(all_pairs)} KSC2 pairs")
        return all_pairs

    log.warning(f"No KSC2 data found in {ksc2_dir}")
    return []


def convert_ksc2(ksc2_dir, output_dir):
    """Convert KSC2 to parquet."""
    pairs = discover_ksc2_structure(ksc2_dir)
    if not pairs:
        return

    by_split = {}
    for audio_path, text_path, split in pairs:
        by_split.setdefault(split, []).append((audio_path, text_path))

    for split, split_pairs in by_split.items():
        log.info(f"KSC2 [{split}]: {len(split_pairs)} pairs")

    output_path = Path(output_dir) / "version=0" / "corpus=ksc2"

    for split, split_pairs in by_split.items():
        log.info(f"Converting KSC2 [{split}]...")
        part_idx = 0
        batch_text, batch_bytes, batch_size = [], [], []

        for audio_path, text_path in tqdm(split_pairs, desc=f"KSC2 {split}"):
            with open(text_path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read().strip()
            if not text:
                continue

            try:
                audio_b, audio_s = process_audio(audio_path)
            except Exception as e:
                log.warning(f"Failed {audio_path}: {e}")
                continue

            batch_text.append(text)
            batch_bytes.append(audio_b)
            batch_size.append(audio_s)

            if len(batch_text) >= ROWS_PER_PART:
                out_file = (output_path / f"split={split}" / "language=kaz_Cyrl"
                           / f"part-{part_idx}.parquet")
                written = write_parquet_batch(batch_text, batch_bytes, batch_size, str(out_file))
                log.info(f"  Wrote {out_file} ({written} rows)")
                part_idx += 1
                batch_text, batch_bytes, batch_size = [], [], []

        if batch_text:
            out_file = (output_path / f"split={split}" / "language=kaz_Cyrl"
                       / f"part-{part_idx}.parquet")
            written = write_parquet_batch(batch_text, batch_bytes, batch_size, str(out_file))
            log.info(f"  Wrote {out_file} ({written} rows)")

    log.info("KSC2 conversion complete.")


def read_arrow_stream(arrow_file):
    """Read Arrow IPC stream file (FLEURS uses stream format, not file format)."""
    try:
        reader = pa.RecordBatchStreamReader(pa.input_stream(str(arrow_file)))
        return reader.read_all()
    except Exception:
        try:
            reader = pa.ipc.open_file(pa.memory_map(str(arrow_file)))
            return reader.read_all()
        except Exception:
            return None


def convert_fleurs(fleurs_dir, output_dir):
    """Convert FLEURS to parquet."""
    output_path = Path(output_dir) / "version=0"
    languages = ["kk_kz", "en_us", "ru_ru"]

    for lang_code in languages:
        fleurs_path = Path(fleurs_dir) / lang_code
        if not fleurs_path.exists():
            log.warning(f"FLEURS {lang_code} not found at {fleurs_path}")
            continue

        lang_target = FLEURS_LANG_MAP[lang_code]
        log.info(f"Loading FLEURS {lang_code} → {lang_target}...")

        # Check if using save_to_disk format (has train/validation/test subdirs with .arrow files)
        # or load_dataset parquet format
        split_dirs = {}
        for split_name in ["train", "validation", "test"]:
            sd = fleurs_path / split_name
            if sd.exists():
                arrow_files = sorted(sd.glob("data-*.arrow"))
                if arrow_files:
                    split_dirs[split_name] = arrow_files

        if not split_dirs:
            log.warning(f"No FLEURS splits found in {fleurs_path}")
            continue

        split_map = {"train": "train", "validation": "dev", "test": "dev"}

        for fleurs_split, our_split in split_map.items():
            arrow_files = split_dirs.get(fleurs_split)
            if not arrow_files:
                continue

            log.info(f"  {fleurs_split} → {our_split}: {len(arrow_files)} files")

            part_idx = 0
            batch_text, batch_bytes, batch_size = [], [], []

            for af in tqdm(arrow_files, desc=f"FLEURS {lang_code} {our_split}"):
                table = read_arrow_stream(af)
                if table is None:
                    log.warning(f"Failed to read {af}")
                    continue

                col_names = table.column_names
                text_col = next((c for c in col_names if "transcript" in c.lower()), None)
                if text_col is None:
                    text_col = "transcription"

                # FLEURS audio is stored as a struct with 'path' field pointing to local .ogg files
                audio_col = next((c for c in col_names if c.lower() == "audio"), None)
                path_col = next((c for c in col_names if c.lower() == "path"), None)

                for row_idx in range(len(table)):
                    text = table.column(text_col)[row_idx].as_py() or ""
                    text = text.strip()
                    if not text:
                        continue

                    audio_path = None
                    if audio_col:
                        try:
                            struct = table.column(audio_col)[row_idx].as_py()
                            if isinstance(struct, dict):
                                audio_path = struct.get("path")
                        except Exception:
                            pass

                    if not audio_path and path_col:
                        audio_path = table.column(path_col)[row_idx].as_py()

                    if not audio_path:
                        continue

                    try:
                        audio_b, audio_s = process_audio(audio_path)
                    except Exception as e:
                        log.warning(f"Failed {audio_path}: {e}")
                        continue

                    batch_text.append(text)
                    batch_bytes.append(audio_b)
                    batch_size.append(audio_s)

                    if len(batch_text) >= ROWS_PER_PART:
                        out_file = (output_path / f"corpus=fleurs"
                                   / f"split={our_split}" / f"language={lang_target}"
                                   / f"part-{part_idx}.parquet")
                        written = write_parquet_batch(batch_text, batch_bytes, batch_size, str(out_file))
                        log.info(f"    Wrote {out_file.name} ({written} rows)")
                        part_idx += 1
                        batch_text, batch_bytes, batch_size = [], [], []

            if batch_text:
                out_file = (output_path / f"corpus=fleurs"
                           / f"split={our_split}" / f"language={lang_target}"
                           / f"part-{part_idx}.parquet")
                written = write_parquet_batch(batch_text, batch_bytes, batch_size, str(out_file))
                log.info(f"    Wrote {out_file.name} ({written} rows)")

    log.info("FLEURS conversion complete.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ksc2-dir", required=True)
    parser.add_argument("--fleurs-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ksc2-only", action="store_true")
    parser.add_argument("--fleurs-only", action="store_true")
    args = parser.parse_args()

    if not args.fleurs_only:
        convert_ksc2(args.ksc2_dir, args.output_dir)
    if not args.ksc2_only:
        convert_fleurs(args.fleurs_dir, args.output_dir)

    log.info("Final dataset structure:")
    for root, dirs, files in os.walk(args.output_dir):
        level = root.replace(args.output_dir, "").count(os.sep)
        indent = "  " * level
        log.info(f"{indent}{os.path.basename(root)}/")
        for f in sorted(files)[:5]:
            log.info(f"{'  ' * (level + 1)}{f}")


if __name__ == "__main__":
    main()
