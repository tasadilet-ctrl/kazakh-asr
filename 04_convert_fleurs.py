#!/usr/bin/env python3
import argparse, logging, glob, os
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
import soundfile as sf
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

TARGET_SR = 16000
ROWS_PER_PART = 4000

FLEURS_LANG_MAP = {"kk_kz": "kaz_Cyrl", "en_us": "eng_Latn", "ru_ru": "rus_Cyrl"}

SCHEMA = pa.schema([
    pa.field("text", pa.string()),
    pa.field("audio_bytes", pa.list_(pa.int8())),
    pa.field("audio_size", pa.int64()),
])

def process_audio(wav_path):
    y, sr = sf.read(str(wav_path))
    if len(y.shape) > 1:
        y = y.mean(axis=0)
    if sr != TARGET_SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR
    import io
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="FLAC", subtype="PCM_16")
    raw = buf.getvalue()
    return np.frombuffer(raw, dtype=np.int8), len(y)

def convert_fleurs(fleurs_dir, fleurs_raw_dir, output_dir):
    od = Path(output_dir)
    for lang_code in ["kk_kz", "en_us", "ru_ru"]:
        lang_target = FLEURS_LANG_MAP[lang_code]
        log.info(f"Processing {lang_code} -> {lang_target}")
        fp = Path(fleurs_dir) / lang_code
        if not fp.exists():
            continue
        for sp_name, our_split in [("train", "train"), ("validation", "dev"), ("test", "test")]:
            sp_dir = fp / sp_name
            if not sp_dir.exists():
                continue
            arrows = sorted(sp_dir.glob("data-*.arrow"))
            raw_dir = Path(fleurs_raw_dir) / lang_code / sp_name
            wavs = sorted(raw_dir.glob("audio_*.wav"))
            if not wavs:
                log.warning(f"  No WAVs for {lang_code}/{sp_name}")
                continue
            log.info(f"  {sp_name} -> {our_split}: {len(wavs)} WAVs, {len(arrows)} arrows")
            out_base = od / f"corpus=fleurs" / f"split={our_split}" / f"language={lang_target}"
            out_base.mkdir(parents=True, exist_ok=True)
            texts, bytes_list, sizes = [], [], []
            wav_idx = 0
            for af in arrows:
                try:
                    r = pa.ipc.open_stream(str(af))
                    t = r.read_all()
                except Exception as e:
                    log.warning(f"  Failed {af}: {e}")
                    continue
                for i in range(len(t)):
                    txt = t.column("transcription")[i].as_py() or ""
                    txt = txt.strip()
                    if not txt:
                        txt = t.column("raw_transcription")[i].as_py() or ""
                    if not txt or wav_idx >= len(wavs):
                        continue
                    wp = str(wavs[wav_idx])
                    try:
                        ab, asz = process_audio(wp)
                        texts.append(txt)
                        bytes_list.append(ab)
                        sizes.append(asz)
                        wav_idx += 1
                    except Exception as e:
                        log.warning(f"  Failed {wp}: {e}")
                        continue
            log.info(f"  Extracted {len(texts)} valid pairs")
            part_idx = 0
            for start in range(0, len(texts), ROWS_PER_PART):
                end = min(start + ROWS_PER_PART, len(texts))
                tbl = pa.table({
                    "text": pa.array(texts[start:end], type=pa.string()),
                    "audio_bytes": pa.array(bytes_list[start:end], type=pa.list_(pa.int8())),
                    "audio_size": pa.array(sizes[start:end], type=pa.int64()),
                }, schema=SCHEMA)
                pf = out_base / f"part-{part_idx}.parquet"
                pq.write_table(tbl, str(pf), row_group_size=100, compression="SNAPPY")
                log.info(f"    Wrote {pf.name} ({end-start} rows)")
                part_idx += 1
    log.info("FLEURS conversion complete.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fleurs-dir", required=True)
    p.add_argument("--fleurs-raw-dir", required=True)
    p.add_argument("--output-dir", required=True)
    a = p.parse_args()
    convert_fleurs(a.fleurs_dir, a.fleurs_raw_dir, a.output_dir)
