#!/usr/bin/env python3
"""
Step 1: Download KSC2 and FLEURS datasets.

KSC2: Download 10 tar.gz parts from HF, concatenate, extract.
FLEURS: Download via datasets library for kk_kz, en_us, ru_ru.

Usage:
    python 01_download_data.py [--output-dir ~/srp/data]
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

OUTPUT_BASE = "/data/home/adilet_tasbolat/srp/data"


def find_cached_parts():
    """Find already-downloaded KSC2 parts in HF cache."""
    cache_roots = [
        Path.home() / ".cache" / "huggingface" / "datasets",
        Path.home() / ".cache" / "huggingface" / "hub",
    ]
    if os.environ.get("HF_DATASETS_CACHE"):
        cache_roots.append(Path(os.environ["HF_DATASETS_CACHE"]))

    parts = []
    seen_inodes = set()
    for cache_root in cache_roots:
        if not cache_root.exists():
            continue
        for root, _dirs, files in os.walk(cache_root):
            for f in files:
                if f.startswith("ISSAI_KSC2.tar.gz.part"):
                    p = Path(root) / f
                    try:
                        inode = (p.stat().st_dev, p.stat().st_ino)
                        if inode not in seen_inodes:
                            seen_inodes.add(inode)
                            parts.append(p)
                    except OSError:
                        parts.append(p)
    parts.sort(key=lambda p: p.name)
    return parts


def download_ksc2(output_dir):
    """Download and extract KSC2."""
    output_path = Path(output_dir)
    ksc2_dir = output_path / "ksc2_extracted"

    if ksc2_dir.exists():
        flac_count = sum(1 for _ in ksc2_dir.rglob("*.flac"))
        if flac_count > 0:
            print(f"[KSC2] Already extracted ({flac_count} .flac files), skipping.")
            return str(ksc2_dir)

    print("[KSC2] Looking for cached parts...")
    cached_parts = find_cached_parts()

    if not cached_parts:
        print("[KSC2] Trying 'find' command...")
        try:
            result = subprocess.run(
                ["find", "/data", "-name", "ISSAI_KSC2.tar.gz.part*", "-type", "f", "2>/dev/null"],
                capture_output=True, text=True
            )
            seen = set()
            for line in result.stdout.strip().split("\n"):
                if not line.strip():
                    continue
                p = Path(line.strip())
                try:
                    inode = (p.stat().st_dev, p.stat().st_ino)
                    if inode not in seen:
                        seen.add(inode)
                        cached_parts.append(p)
                except OSError:
                    cached_parts.append(p)
        except Exception:
            pass

    if cached_parts:
        print(f"[KSC2] Found {len(cached_parts)} cached part(s).")
        for p in cached_parts:
            print(f"      {p}")
    else:
        print("[KSC2] No cached parts. Downloading from HF hub...")

    tmp_dir = output_path / "ksc2_parts_tmp"
    tmp_dir.mkdir(exist_ok=True)

    if not cached_parts:
        # Try snapshot_download first
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(
                repo_id="issai/Kazakh_Speech_Corpus_2",
                repo_type="dataset",
                local_dir=str(tmp_dir),
            )
        except Exception as e:
            print(f"  snapshot_download failed: {e}")
            print("  Trying curl fallback...")
            part_names = [
                "ISSAI_KSC2.tar.gz.partaa", "ISSAI_KSC2.tar.gz.partab",
                "ISSAI_KSC2.tar.gz.partac", "ISSAI_KSC2.tar.gz.partad",
                "ISSAI_KSC2.tar.gz.partae", "ISSAI_KSC2.tar.gz.partaf",
                "ISSAI_KSC2.tar.gz.partag", "ISSAI_KSC2.tar.gz.partah",
                "ISSAI_KSC2.tar.gz.partai", "ISSAI_KSC2.tar.gz.partaj",
            ]
            for name in part_names:
                dest = tmp_dir / name
                if not dest.exists():
                    url = f"https://huggingface.co/datasets/issai/Kazakh_Speech_Corpus_2/resolve/main/{name}"
                    print(f"  Downloading {name}...")
                    subprocess.run(["curl", "-L", "-o", str(dest), url], check=True)

    else:
        import shutil
        for cached in cached_parts:
            dest = tmp_dir / cached.name
            if not dest.exists():
                shutil.copy2(str(cached), str(dest))

    part_files = sorted(tmp_dir.glob("*.part*"))
    if not part_files:
        print("ERROR: No tar parts found!")
        sys.exit(1)

    print(f"[KSC2] Concatenating {len(part_files)} parts...")
    tar_gz_path = tmp_dir / "ISSAI_KSC2.tar.gz"

    with open(tar_gz_path, "wb") as outfile:
        for part in part_files:
            with open(part, "rb") as infile:
                print(f"  + {part.name}")
                while True:
                    chunk = infile.read(64 * 1024 * 1024)
                    if not chunk:
                        break
                    outfile.write(chunk)

    print(f"[KSC2] Combined size: {tar_gz_path.stat().st_size / (1024**3):.1f} GB")
    print("[KSC2] Extracting (this may take a while)...")
    ksc2_dir.mkdir(exist_ok=True)
    result = subprocess.run(
        ["tar", "-xzf", str(tar_gz_path), "-C", str(ksc2_dir)],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"ERROR: tar extraction failed:\n{result.stderr}")
        sys.exit(1)

    flac_count = sum(1 for _ in ksc2_dir.rglob("*.flac"))
    txt_count = sum(1 for _ in ksc2_dir.rglob("*.txt"))
    print(f"[KSC2] Found {flac_count} .flac files, {txt_count} .txt files")
    print(f"[KSC2] Extracted to: {ksc2_dir}")
    return str(ksc2_dir)


def download_fleurs(output_dir):
    """Download FLEURS for Kazakh, English, and Russian."""
    from datasets import load_dataset

    output_path = Path(output_dir)
    fleurs_dir = output_path / "fleurs"
    fleurs_dir.mkdir(exist_ok=True)

    languages = {
        "kk_kz": "Kazakh",
        "en_us": "English",
        "ru_ru": "Russian",
    }

    for lang_code, lang_name in languages.items():
        lang_dir = fleurs_dir / lang_code
        if lang_dir.exists():
            print(f"[FLEURS] {lang_name} ({lang_code}) already saved, skipping.")
            continue

        print(f"\n[FLEURS] Downloading {lang_name} ({lang_code})...")
        fleurs = load_dataset("google/fleurs", lang_code)
        print(f"  Splits: {list(fleurs.keys())}")
        fleurs.save_to_disk(str(lang_dir))
        print(f"  Saved to: {lang_dir}")
        for split_name in ["train", "validation", "test"]:
            if split_name in fleurs:
                print(f"  {split_name}: {len(fleurs[split_name])} samples")

    return str(fleurs_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=OUTPUT_BASE)
    parser.add_argument("--ksc2-only", action="store_true")
    parser.add_argument("--fleurs-only", action="store_true")
    args = parser.parse_args()

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if not args.fleurs_only:
        download_ksc2(output_path)
    if not args.ksc2_only:
        download_fleurs(output_path)

    print("\nDone! Contents:")
    for item in sorted(output_path.iterdir()):
        print(f"  {item.name}")


if __name__ == "__main__":
    main()
