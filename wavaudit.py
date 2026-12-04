#!/usr/bin/env python3
"""
WavAudit - Audio Forensics & Lossless Authenticity Analyzer.

Compares a reference lossless file (e.g., WAV/FLAC) against a lossy counterpart
(e.g., MP3/OGG) using spectral analysis, dynamic range comparison, and sample-accurate
null testing to detect fake/transcoded lossless files.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy import signal


def load_audio(filepath: Path) -> Tuple[np.ndarray, int, sf._SoundFileInfo]:
    """Load an audio file as float64 2D array (samples, channels) and return metadata."""
    if not filepath.is_file():
        raise FileNotFoundError(f"File not found: {filepath}")

    try:
        info = sf.info(str(filepath))
        data, sr = sf.read(str(filepath), dtype="float64", always_2d=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to read audio file '{filepath}': {exc}") from exc

    if data.size == 0 or info.frames == 0:
        raise ValueError(f"Audio file is empty: {filepath}")

    return data, sr, info


def compute_dynamics(data: np.ndarray) -> Dict[str, float]:
    """Compute peak, RMS, crest factor, and clipped sample count."""
    abs_data = np.abs(data)
    peak = float(np.max(abs_data))
    rms = float(np.sqrt(np.mean(data ** 2)))

    peak_dbfs = float(20 * np.log10(peak + 1e-12))
    rms_dbfs = float(20 * np.log10(rms + 1e-12))
    crest_db = float(peak_dbfs - rms_dbfs) if rms > 1e-12 else 0.0
    overshoots = int(np.sum(abs_data > 1.0))

    return {
        "peak_dbfs": round(peak_dbfs, 2),
        "rms_dbfs": round(rms_dbfs, 2),
        "crest_factor_db": round(crest_db, 2),
        "overshoot_samples": overshoots,
    }


def analyze_spectrum(data: np.ndarray, sr: int) -> Tuple[Dict[str, Optional[float]], float]:
    """Compute Welch Power Spectral Density across frequency bands and estimate cutoff."""
    mono = np.mean(data, axis=1)
    nperseg = min(8192, len(mono))
    if nperseg < 256:
        raise ValueError("Audio is too short for reliable spectral analysis.")

    freqs, psd = signal.welch(mono, fs=sr, nperseg=nperseg)
    psd_db = 10 * np.log10(psd + 1e-20)
    nyquist = sr / 2.0

    band_defs = [
        ("0 - 10 kHz", 0, 10000),
        ("10 - 14 kHz", 10000, 14000),
        ("14 - 16 kHz", 14000, 16000),
        ("16 - 18 kHz", 16000, 18000),
        ("18 - 20 kHz", 18000, 20000),
        ("20 - 22 kHz", 20000, min(22050, nyquist)),
    ]
    if nyquist > 22050:
        band_defs.append((f"22 - {nyquist/1000:.1f} kHz", 22050, nyquist))

    bands: Dict[str, Optional[float]] = {}
    for name, f_min, f_max in band_defs:
        if f_min >= nyquist:
            bands[name] = None
            continue
        mask = (freqs >= f_min) & (freqs < f_max)
        bands[name] = round(float(np.mean(psd_db[mask])), 2) if np.any(mask) else None

    # Estimate cutoff frequency where energy drops 85 dB below spectral peak
    peak_db = float(np.max(psd_db))
    threshold = peak_db - 85.0
    above = freqs[psd_db > threshold]
    cutoff_hz = round(float(np.max(above)), 1) if len(above) > 0 else 0.0

    return bands, cutoff_hz


def align_and_null_test(
    ref_data: np.ndarray, cmp_data: np.ndarray, sr: int
) -> Dict[str, float]:
    """Align two audio signals via FFT cross-correlation and perform a null test."""
    ref_mono = np.mean(ref_data, axis=1)
    cmp_mono = np.mean(cmp_data, axis=1)

    min_len = min(len(ref_mono), len(cmp_mono))
    # Use up to 10 seconds from the middle third for alignment
    start = min_len // 3
    window = min(sr * 10, min_len - start)
    if window < sr:
        start = 0
        window = min_len

    seg_ref = ref_mono[start : start + window]
    seg_cmp = cmp_mono[start : start + window]

    # Remove DC offset before correlation
    seg_ref = seg_ref - np.mean(seg_ref)
    seg_cmp = seg_cmp - np.mean(seg_cmp)

    corr = signal.correlate(seg_ref, seg_cmp, mode="full", method="fft")
    lags = signal.correlation_lags(len(seg_ref), len(seg_cmp), mode="full")
    lag = int(lags[int(np.argmax(corr))])

    if lag > 0:
        ref_aligned = ref_data[lag:]
        cmp_aligned = cmp_data
    elif lag < 0:
        ref_aligned = ref_data
        cmp_aligned = cmp_data[-lag:]
    else:
        ref_aligned = ref_data
        cmp_aligned = cmp_data

    common_len = min(len(ref_aligned), len(cmp_aligned))
    margin = min(sr, common_len // 10)
    if common_len - 2 * margin <= 0:
        margin = 0

    ref_trim = ref_aligned[margin : common_len - margin]
    cmp_trim = cmp_aligned[margin : common_len - margin]

    diff = ref_trim - cmp_trim
    rms_ref = float(np.sqrt(np.mean(ref_trim ** 2)))
    rms_diff = float(np.sqrt(np.mean(diff ** 2)))
    max_diff = float(np.max(np.abs(diff)))

    snr_db = float(20 * np.log10((rms_ref + 1e-12) / (rms_diff + 1e-12)))
    residual_dbfs = float(20 * np.log10(rms_diff + 1e-12))

    # Pearson correlation
    ref_flat = ref_trim.flatten()
    cmp_flat = cmp_trim.flatten()
    if np.std(ref_flat) < 1e-12 or np.std(cmp_flat) < 1e-12:
        corr_coef = 0.0
    else:
        corr_coef = float(np.corrcoef(ref_flat, cmp_flat)[0, 1])

    return {
        "lag_samples": lag,
        "lag_ms": round((lag / sr) * 1000.0, 2),
        "correlation": round(corr_coef, 6),
        "snr_db": round(snr_db, 2),
        "residual_dbfs": round(residual_dbfs, 2),
        "max_diff": round(max_diff, 6),
    }


def evaluate_verdict(
    ref_dyn: Dict[str, float],
    cmp_dyn: Dict[str, float],
    ref_bands: Dict[str, Optional[float]],
    cmp_bands: Dict[str, Optional[float]],
    ref_cutoff: float,
    cmp_cutoff: float,
    null_res: Optional[Dict[str, float]],
) -> Dict[str, Any]:
    """Synthesize forensic indicators into an automated authenticity verdict."""
    reasons: List[str] = []
    authentic_signals = 0
    fake_signals = 0

    # 1. Check if tracks actually match
    if null_res is not None and null_res["correlation"] < 0.85:
        return {
            "status": "MISMATCHED TRACKS",
            "confidence": "HIGH",
            "summary": "The two files do not appear to be the same audio track (or have major timing/speed differences).",
            "reasons": [f"Low waveform correlation ({null_res['correlation']:.4f})."],
        }

    # 2. High-frequency band check (20-22 kHz)
    ref_20_22 = ref_bands.get("20 - 22 kHz")
    cmp_20_22 = cmp_bands.get("20 - 22 kHz")
    if ref_20_22 is not None and cmp_20_22 is not None:
        hf_gap = ref_20_22 - cmp_20_22
        if hf_gap >= 15.0 and cmp_20_22 < -125.0:
            authentic_signals += 2
            reasons.append(
                f"Reference retains high-frequency content in 20-22 kHz (+{hf_gap:.1f} dB over lossy file)."
            )
        elif ref_20_22 < -135.0 and cmp_20_22 < -135.0:
            fake_signals += 2
            reasons.append(
                f"Both files show a hard brickwall drop in 20-22 kHz (Ref: {ref_20_22:.1f} dB, Cmp: {cmp_20_22:.1f} dB)."
            )

    # 3. Low spectral cutoff on the reference file itself
    if ref_cutoff < 17500.0:
        fake_signals += 2
        reasons.append(
            f"Reference file has an unusually low spectral cutoff ({ref_cutoff:.0f} Hz), typical of a lossy transcode."
        )
    elif ref_cutoff > cmp_cutoff + 300.0:
        authentic_signals += 1
        reasons.append(
            f"Reference extends higher in frequency ({ref_cutoff:.0f} Hz vs {cmp_cutoff:.0f} Hz)."
        )

    # 4. Null test residual check
    if null_res is not None:
        snr = null_res["snr_db"]
        if snr >= 65.0:
            fake_signals += 3
            reasons.append(
                f"Null test shows near-identical waveforms (SNR: {snr:.1f} dB, residual: {null_res['residual_dbfs']:.1f} dBFS)."
            )
        elif 20.0 <= snr <= 50.0:
            authentic_signals += 1
            reasons.append(
                f"Null test residual ({null_res['residual_dbfs']:.1f} dBFS, SNR {snr:.1f} dB) is consistent with lossless vs lossy encoding."
            )

    # 5. Inter-sample / lossy peak overshoot check
    if cmp_dyn["peak_dbfs"] > 0.0 and ref_dyn["peak_dbfs"] <= 0.0:
        authentic_signals += 1
        reasons.append(
            f"Lossy file exhibits encoding peak overshoot ({cmp_dyn['peak_dbfs']:+.2f} dBFS) absent from reference ({ref_dyn['peak_dbfs']:+.2f} dBFS)."
        )

    # Final decision
    if fake_signals >= 2 and authentic_signals == 0:
        status = "LIKELY FAKE / TRANSCODED LOSSLESS"
        confidence = "HIGH" if fake_signals >= 3 else "MEDIUM"
        summary = "The reference file likely originates from a lossy source (such as an MP3) rather than a true lossless master."
    elif authentic_signals >= 2 and fake_signals == 0:
        status = "LIKELY AUTHENTIC LOSSLESS"
        confidence = "HIGH" if authentic_signals >= 3 else "MEDIUM"
        summary = "The reference file contains genuine lossless audio data not present in the lossy version."
    else:
        status = "INCONCLUSIVE"
        confidence = "LOW"
        summary = "Mixed or insufficient forensic indicators. Manual spectrogram inspection is recommended."

    return {
        "status": status,
        "confidence": confidence,
        "summary": summary,
        "reasons": reasons,
    }


def format_report(report: Dict[str, Any]) -> str:
    """Format the analysis dictionary into a readable CLI report."""
    lines: List[str] = []
    lines.append("=" * 60)
    lines.append("              WAVAUDIT - AUDIO FORENSICS REPORT")
    lines.append("=" * 60)
    lines.append("")

    for key, label in [("reference", "REFERENCE (LOSSLESS)"), ("comparison", "COMPARISON (LOSSY)")]:
        item = report[key]
        dyn = item["dynamics"]
        lines.append(f"[{label}] {item['filename']}")
        lines.append(f"  Size           : {item['size_mb']:.2f} MB")
        lines.append(f"  Format/Subtype : {item['format']} / {item['subtype']}")
        lines.append(f"  Sample Rate    : {item['samplerate']} Hz | Channels: {item['channels']}")
        lines.append(f"  Duration       : {item['duration_s']:.3f} s ({item['frames']} samples)")
        lines.append(
            f"  Peak / RMS     : {dyn['peak_dbfs']:+.2f} dBFS / {dyn['rms_dbfs']:+.2f} dBFS "
            f"(Crest: {dyn['crest_factor_db']:.2f} dB, Overshoots: {dyn['overshoot_samples']})"
        )
        lines.append("")

    spec = report["spectral"]
    lines.append("--- SPECTRAL ANALYSIS (Average Energy in dB) ---")
    lines.append(
        f"  Estimated Cutoff (-85 dB) : Ref = {spec['ref_cutoff_hz']:.0f} Hz | "
        f"Cmp = {spec['cmp_cutoff_hz']:.0f} Hz"
    )
    lines.append(f"  {'Band':<16} | {'Ref (dB)':>10} | {'Cmp (dB)':>10} | {'Diff (R-C)':>11}")
    lines.append(f"  {'-'*16}-+-{'-'*10}-+-{'-'*10}-+-{'-'*11}")
    for band, ref_val in spec["ref_bands"].items():
        cmp_val = spec["cmp_bands"].get(band)
        if ref_val is not None and cmp_val is not None:
            lines.append(
                f"  {band:<16} | {ref_val:>10.2f} | {cmp_val:>10.2f} | {ref_val - cmp_val:>+11.2f}"
            )
    lines.append("")

    lines.append("--- NULL TEST (Aligned Ref - Cmp) ---")
    null_res = report["null_test"]
    if null_res is not None:
        lines.append(f"  Alignment Lag  : {null_res['lag_samples']} samples ({null_res['lag_ms']:+.2f} ms)")
        lines.append(f"  Correlation    : {null_res['correlation']:.6f}")
        lines.append(f"  SNR (Sig/Diff) : {null_res['snr_db']:.2f} dB")
        lines.append(
            f"  Residual Level : {null_res['residual_dbfs']:.2f} dBFS (Max diff: {null_res['max_diff']:.6f})"
        )
    else:
        lines.append("  Skipped: Sample rate or channel count mismatch between files.")
    lines.append("")

    verdict = report["verdict"]
    lines.append("=" * 60)
    lines.append(f"  VERDICT    : {verdict['status']} (Confidence: {verdict['confidence']})")
    lines.append("=" * 60)
    lines.append(f"  {verdict['summary']}")
    if verdict["reasons"]:
        lines.append("")
        lines.append("  Key Findings:")
        for reason in verdict["reasons"]:
            lines.append(f"   - {reason}")
    lines.append("")

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wavaudit",
        description="Analyze and compare a lossless audio file against a lossy file to detect fake/transcoded lossless audio.",
    )
    parser.add_argument("reference", type=Path, help="Path to the lossless file (e.g., WAV, FLAC)")
    parser.add_argument("comparison", type=Path, help="Path to the lossy file (e.g., MP3, OGG)")
    parser.add_argument("-o", "--output", type=Path, help="Save the text report to a file")
    parser.add_argument("--json", dest="json_output", type=Path, help="Export full results as JSON")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        ref_data, ref_sr, ref_info = load_audio(args.reference)
        cmp_data, cmp_sr, cmp_info = load_audio(args.comparison)

        ref_dyn = compute_dynamics(ref_data)
        cmp_dyn = compute_dynamics(cmp_data)

        ref_bands, ref_cutoff = analyze_spectrum(ref_data, ref_sr)
        cmp_bands, cmp_cutoff = analyze_spectrum(cmp_data, cmp_sr)

        null_res = None
        if ref_sr == cmp_sr and ref_data.shape[1] == cmp_data.shape[1]:
            null_res = align_and_null_test(ref_data, cmp_data, ref_sr)

        verdict = evaluate_verdict(
            ref_dyn, cmp_dyn, ref_bands, cmp_bands, ref_cutoff, cmp_cutoff, null_res
        )

        report_data = {
            "reference": {
                "filename": args.reference.name,
                "size_mb": round(os.path.getsize(args.reference) / (1024 * 1024), 2),
                "format": ref_info.format,
                "subtype": ref_info.subtype,
                "samplerate": ref_info.samplerate,
                "channels": ref_info.channels,
                "duration_s": round(ref_info.duration, 3),
                "frames": ref_info.frames,
                "dynamics": ref_dyn,
            },
            "comparison": {
                "filename": args.comparison.name,
                "size_mb": round(os.path.getsize(args.comparison) / (1024 * 1024), 2),
                "format": cmp_info.format,
                "subtype": cmp_info.subtype,
                "samplerate": cmp_info.samplerate,
                "channels": cmp_info.channels,
                "duration_s": round(cmp_info.duration, 3),
                "frames": cmp_info.frames,
                "dynamics": cmp_dyn,
            },
            "spectral": {
                "ref_cutoff_hz": ref_cutoff,
                "cmp_cutoff_hz": cmp_cutoff,
                "ref_bands": ref_bands,
                "cmp_bands": cmp_bands,
            },
            "null_test": null_res,
            "verdict": verdict,
        }

        text_report = format_report(report_data)
        print(text_report)

        if args.output:
            args.output.write_text(text_report, encoding="utf-8")
            print(f"[+] Text report saved to: {args.output}")

        if args.json_output:
            args.json_output.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
            print(f"[+] JSON report saved to: {args.json_output}")

        return 0

    except Exception as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())