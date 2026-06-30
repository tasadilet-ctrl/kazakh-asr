#!/usr/bin/env python3
"""
Step 8: Evaluate ASR model on FLEURS test sets.
"""

import argparse, json, logging, os, sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm
import pyarrow as pa

try:
    from jiwer import wer as jiwer_wer, cer as jiwer_cer
except ImportError:
    print("ERROR: pip install jiwer")
    sys.exit(1)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

LANG_MAP = {
    "kk_kz": ("kaz_Cyrl", "Kazakh"),
    "en_us": ("eng_Latn", "English"),
    "ru_ru": ("rus_Cyrl", "Russian"),
}


def compute_wer(refs, hyps):
    return jiwer_wer(" ".join(refs), " ".join(hyps)) * 100


def compute_cer(refs, hyps):
    return jiwer_cer("".join(refs), "".join(hyps)) * 100


def load_model(checkpoint_dir=None, device=None):
    """Load Wav2Vec2 ASR model."""
    if device is None:
        device = torch.device("cuda")

    from fairseq2.models import load_model as fairseq2_load_model

    if checkpoint_dir:
        log.info(f"Loading from: {checkpoint_dir}")
        model_path = Path(checkpoint_dir) / "model" / "pp_00" / "tp_00" / "sdp_00.pt"
        if not model_path.exists():
            log.error(f"Not found: {model_path}")
            sys.exit(1)

        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        clean_sd = {}
        for k, v in state_dict.items():
            while k.startswith("fsdp.") or k.startswith("module."):
                k = k[len("fsdp."):] if k.startswith("fsdp.") else k[len("module."):]
            clean_sd[k] = v

        model = fairseq2_load_model("omniASR_CTC_300M")
        missing, unexpected = model.load_state_dict(clean_sd, strict=False)
        log.info(f"Loaded {len(clean_sd)} weights, {len(missing)} missing")
    else:
        model = fairseq2_load_model("omniASR_CTC_300M")

    model = model.to(device)
    model.eval()
    return model


# Cache tokenizer and decoder
_tokenizer = None
_decoder = None
_sp_model = None
def get_tokenizer():
    global _tokenizer, _decoder, _sp_model
    if _tokenizer is None:
        from fairseq2.data.tokenizers import load_tokenizer
        _tokenizer = load_tokenizer("omniASR_tokenizer_v1")
        _decoder = _tokenizer.create_decoder()
        _sp_model = _tokenizer._model
    return _tokenizer, _decoder, _sp_model


def transcribe(model, audio_path, device):
    """Transcribe using model.forward + CTC greedy decode."""
    import librosa
    from fairseq2.nn import batch_layout as bl

    waveform, sr = sf.read(str(audio_path))
    if len(waveform.shape) > 1:
        waveform = waveform.mean(axis=1)
    if sr != 16000:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=16000)

    waveform = waveform.astype(np.float32)
    waveform = waveform / (np.max(np.abs(waveform)) + 1e-8)

    seq_len = len(waveform)
    audio_tensor = torch.from_numpy(waveform).unsqueeze(0).to(device)
    layout = bl.BatchLayout((1, seq_len), [seq_len], device=device)

    with torch.no_grad():
        result = model(audio_tensor, layout, return_logits=True)
        logits = result[0] if isinstance(result, tuple) else result
        probs = torch.softmax(logits, dim=-1)
        tokens = torch.argmax(probs, dim=-1)[0]

        # Remove consecutive duplicates (CTC blank)
        unique = []
        prev = -1
        for t in tokens.cpu().tolist():
            if t != prev:
                unique.append(t)
            prev = t

        _, decoder, sp_model = get_tokenizer()
        # CTC blank is pad_idx (1); also skip bos(0), eos(2), unk(3)
        special = {sp_model.pad_idx, sp_model.bos_idx, sp_model.eos_idx, sp_model.unk_idx, -1}
        str_tokens = []
        for tid in unique:
            if tid in special:
                continue
            str_tokens.append(sp_model.index_to_token(tid))
        text = decoder.decode_from_tokens(str_tokens)

    return str(text)


def load_fleurs_samples(fleurs_dir, fleurs_raw_dir, lang_code, split="test"):
    """Load from Arrow + WAVs, bypassing datasets/torchcodec."""
    fleurs_path = Path(fleurs_dir) / lang_code
    split_dir = fleurs_path / split
    raw_dir = Path(fleurs_raw_dir) / lang_code / split

    if not split_dir.exists():
        return []

    arrows = sorted(split_dir.glob("data-*.arrow"))
    wavs = sorted(raw_dir.glob("audio_*.wav"))
    log.info(f"  {lang_code}/{split}: {len(arrows)} arrows, {len(wavs)} WAVs")

    samples = []
    wav_idx = 0
    for af in arrows:
        try:
            reader = pa.ipc.open_stream(str(af))
            table = reader.read_all()
        except Exception as e:
            log.warning(f"Failed {af}: {e}")
            continue

        for i in range(len(table)):
            txt = (table.column("transcription")[i].as_py() or "").strip().lower()
            if not txt:
                txt = (table.column("raw_transcription")[i].as_py() or "").strip().lower()
            if not txt or wav_idx >= len(wavs):
                continue
            samples.append({"text": txt, "audio_path": str(wavs[wav_idx])})
            wav_idx += 1

    log.info(f"  Loaded {len(samples)} samples")
    return samples


def evaluate_language(model, fleurs_dir, fleurs_raw_dir, lang_code, max_samples=None, device=None):
    """Evaluate on one FLEURS language."""
    if isinstance(device, str):
        device = torch.device(device)

    lang_name = LANG_MAP.get(lang_code, ("", "?"))[1]
    log.info(f"\nEvaluating {lang_name} ({lang_code})")

    samples = load_fleurs_samples(fleurs_dir, fleurs_raw_dir, lang_code, "test")
    if not samples:
        return None

    if max_samples:
        samples = samples[:max_samples]

    log.info(f"Transcribing {len(samples)} samples...")
    refs, hyps = [], []

    for s in tqdm(samples, desc=lang_code):
        try:
            hyp = transcribe(model, s["audio_path"], device)
            hyp = hyp.lower() if hyp else ""
        except Exception as e:
            log.warning(f"Failed: {e}")
            hyp = ""
        refs.append(s["text"])
        hyps.append(hyp)

    if not refs:
        return None

    wer = compute_wer(refs, hyps)
    cer = compute_cer(refs, hyps)

    for i in range(min(3, len(refs))):
        log.info(f"  Ref: {refs[i]}")
        log.info(f"  Hyp: {hyps[i]}")

    log.info(f"  WER: {wer:.2f}%  CER: {cer:.2f}%")
    return {"language": lang_code, "samples": len(refs), "wer": wer, "cer": cer}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint-path", default=None)
    p.add_argument("--fleurs-dir", required=True)
    p.add_argument("--fleurs-raw-dir", required=True)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", default=None)
    a = p.parse_args()

    device = torch.device(a.device)
    model = load_model(checkpoint_dir=a.checkpoint_path, device=device)

    results = []
    for lc in ["kk_kz", "en_us", "ru_ru"]:
        r = evaluate_language(model, a.fleurs_dir, a.fleurs_raw_dir, lc,
                              max_samples=a.max_samples, device=device)
        if r:
            results.append(r)

    log.info(f"\n{'='*60}")
    log.info(f"{'Language':<12} {'Samples':<10} {'WER':<10} {'CER':<10}")
    log.info("-"*42)
    for r in results:
        log.info(f"{r['language']:<12} {r['samples']:<10} {r['wer']:<10.2f} {r['cer']:<10.2f}")

    if a.output:
        with open(a.output, "w") as f:
            json.dump(results, f, indent=2)
        log.info(f"Saved to {a.output}")


if __name__ == "__main__":
    main()
