import csv
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List

import numpy as np

from models import AnalysisResult
from plotting import (
    build_waveform_figure,
    build_frame_features_figure,
    build_pitch_figure,
    build_dashboard_figure,
    build_spectrum_figure,
    build_cepstrum_figure,
    build_spectrogram_figure,
    build_frequency_features_figure,
    build_window_comparison_figure,
)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalize(value: Any):
    if value is None:
        return ""

    if isinstance(value, (np.bool_, bool)):
        return int(value)

    if isinstance(value, (np.integer, int)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        value = float(value)
        if not np.isfinite(value):
            return ""
        return round(value, 6)

    return value


def append_rows_csv(path: Path, rows: List[Dict[str, Any]]):
    if not rows:
        return

    fieldnames = list(rows[0].keys())
    write_header = True

    if path.exists() and path.stat().st_size > 0:
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f, delimiter=";")
            existing_header = next(reader, [])

        if existing_header and existing_header != fieldnames:
            raise ValueError(
                f"Plik zbiorczy {path.name} ma inny układ kolumn. "
                "Usuń stary plik albo wybierz pusty katalog eksportu."
            )

        write_header = False

    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def get_clip_name(result: AnalysisResult) -> str:
    return Path(result.audio.file_path).name


def analysis_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def array_value(values: np.ndarray, index: int):
    if values is None:
        return ""

    if index < 0 or index >= len(values):
        return ""

    return normalize(values[index])


def summary_row(result: AnalysisResult) -> Dict[str, Any]:
    row = {key: normalize(value) for key, value in result.summary.items()}
    row["analysis_timestamp"] = analysis_timestamp()
    row["file_path"] = result.audio.file_path
    return row


def frame_rows(result: AnalysisResult) -> List[Dict[str, Any]]:
    clip_name = get_clip_name(result)
    rows = []
    ts = analysis_timestamp()

    f0_cepstrum = np.asarray(getattr(result, "f0_cepstrum", np.array([], dtype=float)), dtype=float)
    cepstrum_confidence = np.asarray(getattr(result, "cepstrum_confidence", np.array([], dtype=float)), dtype=float)

    for i in range(result.frame_times.size):
        rows.append({
            "analysis_timestamp": ts,
            "clip_name": clip_name,
            "file_path": result.audio.file_path,
            "frame_index": i,
            "time_sec": normalize(result.frame_times[i]),

            "volume": normalize(result.volumes[i]),
            "ste": normalize(result.stes[i]),
            "zcr": normalize(result.zcrs[i]),

            "silent": int(result.silent_mask[i]),

            "f0_autocorr_hz": normalize(result.f0_autocorr[i]),
            "f0_amdf_hz": normalize(result.f0_amdf[i]),
            "f0_cepstrum_hz": array_value(f0_cepstrum, i),

            "autocorr_confidence": normalize(result.autocorr_confidence[i]),
            "amdf_confidence": normalize(result.amdf_confidence[i]),
            "cepstrum_confidence": array_value(cepstrum_confidence, i),

            "voiced": int(result.voiced_mask[i]),

            "spectral_centroid_hz": array_value(result.spectral_centroid_hz, i),
            "effective_bandwidth_hz": array_value(result.effective_bandwidth_hz, i),
            "spectral_flatness": array_value(result.spectral_flatness, i),
            "spectral_crest_factor": array_value(result.spectral_crest_factor, i),
        })

    return rows


def selected_fragment_rows(result: AnalysisResult) -> List[Dict[str, Any]]:
    clip_name = get_clip_name(result)
    rows = []
    ts = analysis_timestamp()

    selected_time = np.asarray(result.selected_fragment_time, dtype=float)
    selected_raw = np.asarray(result.selected_fragment_raw, dtype=float)
    selected_windowed = np.asarray(result.selected_fragment_windowed, dtype=float)
    selected_window_values = np.asarray(result.selected_window_values, dtype=float)

    if selected_time.size == 0 or selected_raw.size == 0:
        return rows

    selected_centered = selected_raw - np.mean(selected_raw)

    n = selected_time.size
    for i in range(n):
        rows.append({
            "analysis_timestamp": ts,
            "clip_name": clip_name,
            "file_path": result.audio.file_path,
            "window_name": result.config.frequency_window_name,
            "fragment_start_sec": normalize(result.config.spectrum_start_sec),
            "fragment_length_ms": normalize(result.config.spectrum_length_ms),
            "sample_index": i,
            "time_sec": normalize(selected_time[i]),
            "raw_centered": normalize(selected_centered[i]),
            "windowed": array_value(selected_windowed, i),
            "window_value": array_value(selected_window_values, i),
        })

    return rows


def spectrum_rows(result: AnalysisResult) -> List[Dict[str, Any]]:
    clip_name = get_clip_name(result)
    rows = []
    ts = analysis_timestamp()

    frequencies = np.asarray(result.spectrum_frequencies_hz, dtype=float)
    magnitude = np.asarray(result.spectrum_magnitude, dtype=float)
    power = np.asarray(result.spectrum_power, dtype=float)
    power_db = np.asarray(result.spectrum_power_db, dtype=float)

    if frequencies.size == 0:
        return rows

    peak_frequency_hz = result.summary.get("spectrum_peak_frequency_hz")

    for i in range(frequencies.size):
        is_peak = 0
        if peak_frequency_hz is not None:
            try:
                if np.isfinite(float(peak_frequency_hz)):
                    if abs(float(frequencies[i]) - float(peak_frequency_hz)) < 1e-9:
                        is_peak = 1
            except (TypeError, ValueError):
                is_peak = 0

        rows.append({
            "analysis_timestamp": ts,
            "clip_name": clip_name,
            "file_path": result.audio.file_path,
            "window_name": result.config.frequency_window_name,
            "fragment_start_sec": normalize(result.config.spectrum_start_sec),
            "fragment_length_ms": normalize(result.config.spectrum_length_ms),
            "bin_index": i,
            "frequency_hz": normalize(frequencies[i]),
            "magnitude": array_value(magnitude, i),
            "power": array_value(power, i),
            "power_db": array_value(power_db, i),
            "is_peak": is_peak,
        })

    return rows


def cepstrum_rows(result: AnalysisResult) -> List[Dict[str, Any]]:
    clip_name = get_clip_name(result)
    rows = []
    ts = analysis_timestamp()

    quefrency_sec = np.asarray(getattr(result, "cepstrum_quefrency_sec", np.array([], dtype=float)), dtype=float)
    cepstrum_values = np.asarray(getattr(result, "cepstrum_values", np.array([], dtype=float)), dtype=float)

    if quefrency_sec.size == 0 or cepstrum_values.size == 0:
        return rows

    min_quefrency_sec = 1.0 / float(result.config.f0_max_hz)
    max_quefrency_sec = 1.0 / float(result.config.f0_min_hz)

    in_range_mask = (quefrency_sec >= min_quefrency_sec) & (quefrency_sec <= max_quefrency_sec)

    peak_index = -1
    if np.any(in_range_mask):
        range_indices = np.where(in_range_mask)[0]
        local_values = cepstrum_values[range_indices]
        local_peak_index = int(np.argmax(local_values))
        peak_index = int(range_indices[local_peak_index])

    for i in range(cepstrum_values.size):
        quefrency = float(quefrency_sec[i])
        quefrency_ms = quefrency * 1000.0

        if quefrency > 0.0:
            frequency_from_quefrency = 1.0 / quefrency
        else:
            frequency_from_quefrency = None

        rows.append({
            "analysis_timestamp": ts,
            "clip_name": clip_name,
            "file_path": result.audio.file_path,
            "window_name": result.config.frequency_window_name,
            "fragment_start_sec": normalize(result.config.spectrum_start_sec),
            "fragment_length_ms": normalize(result.config.spectrum_length_ms),
            "f0_min_hz": normalize(result.config.f0_min_hz),
            "f0_max_hz": normalize(result.config.f0_max_hz),
            "quefrency_index": i,
            "quefrency_sec": normalize(quefrency),
            "quefrency_ms": normalize(quefrency_ms),
            "frequency_from_quefrency_hz": normalize(frequency_from_quefrency),
            "cepstrum_value": normalize(cepstrum_values[i]),
            "in_f0_search_range": int(in_range_mask[i]),
            "is_peak_in_f0_range": int(i == peak_index),
        })

    return rows


def spectrogram_rows(result: AnalysisResult) -> List[Dict[str, Any]]:
    clip_name = get_clip_name(result)
    rows = []
    ts = analysis_timestamp()

    times_sec = np.asarray(getattr(result, "spectrogram_times_sec", np.array([], dtype=float)), dtype=float)
    frequencies_hz = np.asarray(getattr(result, "spectrogram_frequencies_hz", np.array([], dtype=float)), dtype=float)
    power = np.asarray(getattr(result, "spectrogram_power", np.zeros((0, 0), dtype=float)), dtype=float)
    power_db = np.asarray(getattr(result, "spectrogram_power_db", np.zeros((0, 0), dtype=float)), dtype=float)

    if times_sec.size == 0 or frequencies_hz.size == 0 or power.size == 0 or power_db.size == 0:
        return rows

    if power.shape != power_db.shape:
        return rows

    if power.shape[0] != times_sec.size or power.shape[1] != frequencies_hz.size:
        return rows

    peak_time_index = -1
    peak_freq_index = -1

    if power_db.size > 0:
        peak_flat_index = int(np.argmax(power_db))
        peak_time_index, peak_freq_index = np.unravel_index(peak_flat_index, power_db.shape)

    for time_index in range(times_sec.size):
        for freq_index in range(frequencies_hz.size):
            rows.append({
                "analysis_timestamp": ts,
                "clip_name": clip_name,
                "file_path": result.audio.file_path,
                "window_name": result.config.frequency_window_name,
                "frame_ms": normalize(result.config.frame_ms),
                "hop_ms": normalize(result.config.hop_ms),
                "time_bin_index": time_index,
                "time_sec": normalize(times_sec[time_index]),
                "frequency_bin_index": freq_index,
                "frequency_hz": normalize(frequencies_hz[freq_index]),
                "power": normalize(power[time_index, freq_index]),
                "power_db": normalize(power_db[time_index, freq_index]),
                "is_peak": int(time_index == peak_time_index and freq_index == peak_freq_index),
            })

    return rows


def clip_window_rows(result: AnalysisResult) -> List[Dict[str, Any]]:
    clip_name = get_clip_name(result)
    rows = []
    ts = analysis_timestamp()

    for window in result.clip_windows:
        row = {
            "analysis_timestamp": ts,
            "clip_name": clip_name,
            "file_path": result.audio.file_path,
            "clip_index": window.clip_index,
            "start_sec": normalize(window.start_s),
            "end_sec": normalize(window.end_s),
            "label": window.label,
            "confidence": normalize(window.confidence),
            "speech_score": normalize(window.speech_score),
            "music_score": normalize(window.music_score),
            "reasons": " | ".join(window.reasons),
        }

        for key, value in window.features.items():
            row[key] = normalize(value)

        rows.append(row)

    return rows


def segment_rows(result: AnalysisResult) -> List[Dict[str, Any]]:
    clip_name = get_clip_name(result)
    rows = []
    ts = analysis_timestamp()

    for i, segment in enumerate(result.merged_segments):
        rows.append({
            "analysis_timestamp": ts,
            "clip_name": clip_name,
            "file_path": result.audio.file_path,
            "segment_index": i,
            "start_sec": normalize(segment["start_s"]),
            "end_sec": normalize(segment["end_s"]),
            "label": segment["label"],
            "confidence": normalize(segment["confidence"]),
        })

    return rows


def export_analysis_to_csv(result: AnalysisResult, output_root: str):
    csv_dir = ensure_dir(Path(output_root) / "csv")

    summary_path = csv_dir / "summary_all.csv"
    frame_path = csv_dir / "frame_features_all.csv"
    selected_fragment_path = csv_dir / "selected_fragment_all.csv"
    spectrum_path = csv_dir / "spectrum_all.csv"
    cepstrum_path = csv_dir / "cepstrum_all.csv"
    spectrogram_path = csv_dir / "spectrogram_all.csv"
    clip_path = csv_dir / "clip_windows_all.csv"
    segment_path = csv_dir / "segments_all.csv"

    append_rows_csv(summary_path, [summary_row(result)])
    append_rows_csv(frame_path, frame_rows(result))
    append_rows_csv(selected_fragment_path, selected_fragment_rows(result))
    append_rows_csv(spectrum_path, spectrum_rows(result))
    append_rows_csv(cepstrum_path, cepstrum_rows(result))
    append_rows_csv(spectrogram_path, spectrogram_rows(result))
    append_rows_csv(clip_path, clip_window_rows(result))
    append_rows_csv(segment_path, segment_rows(result))

    return {
        "summary_csv": str(summary_path),
        "frames_csv": str(frame_path),
        "selected_fragment_csv": str(selected_fragment_path),
        "spectrum_csv": str(spectrum_path),
        "cepstrum_csv": str(cepstrum_path),
        "spectrogram_csv": str(spectrogram_path),
        "clips_csv": str(clip_path),
        "segments_csv": str(segment_path),
    }


def export_analysis_plots(result: AnalysisResult, output_root: str):
    plot_root = ensure_dir(Path(output_root) / "plots")

    waveform_dir = ensure_dir(plot_root / "waveform")
    features_dir = ensure_dir(plot_root / "frame_features")
    pitch_dir = ensure_dir(plot_root / "pitch")
    spectrum_dir = ensure_dir(plot_root / "spectrum")
    cepstrum_dir = ensure_dir(plot_root / "cepstrum")
    spectrogram_dir = ensure_dir(plot_root / "spectrogram")
    frequency_features_dir = ensure_dir(plot_root / "frequency_features")
    window_comparison_dir = ensure_dir(plot_root / "window_comparison")
    dashboard_dir = ensure_dir(plot_root / "dashboard")

    stem = Path(result.audio.file_path).stem

    waveform_path = waveform_dir / f"{stem}_waveform.png"
    features_path = features_dir / f"{stem}_frame_features.png"
    pitch_path = pitch_dir / f"{stem}_pitch.png"
    spectrum_path = spectrum_dir / f"{stem}_spectrum.png"
    cepstrum_path = cepstrum_dir / f"{stem}_cepstrum.png"
    spectrogram_path = spectrogram_dir / f"{stem}_spectrogram.png"
    frequency_features_path = frequency_features_dir / f"{stem}_frequency_features.png"
    window_comparison_path = window_comparison_dir / f"{stem}_window_comparison.png"
    dashboard_path = dashboard_dir / f"{stem}_dashboard.png"

    build_waveform_figure(result).savefig(waveform_path, bbox_inches="tight")
    build_frame_features_figure(result).savefig(features_path, bbox_inches="tight")
    build_pitch_figure(result).savefig(pitch_path, bbox_inches="tight")
    build_spectrum_figure(result).savefig(spectrum_path, bbox_inches="tight")
    build_cepstrum_figure(result).savefig(cepstrum_path, bbox_inches="tight")
    build_spectrogram_figure(result).savefig(spectrogram_path, bbox_inches="tight")
    build_frequency_features_figure(result).savefig(frequency_features_path, bbox_inches="tight")
    build_window_comparison_figure(result).savefig(window_comparison_path, bbox_inches="tight")
    build_dashboard_figure(result).savefig(dashboard_path, bbox_inches="tight")

    return {
        "waveform_png": str(waveform_path),
        "features_png": str(features_path),
        "pitch_png": str(pitch_path),
        "spectrum_png": str(spectrum_path),
        "cepstrum_png": str(cepstrum_path),
        "spectrogram_png": str(spectrogram_path),
        "frequency_features_png": str(frequency_features_path),
        "window_comparison_png": str(window_comparison_path),
        "dashboard_png": str(dashboard_path),
    }


def export_analysis_bundle(result: AnalysisResult, output_root: str):
    exported = {}
    exported.update(export_analysis_to_csv(result, output_root))
    exported.update(export_analysis_plots(result, output_root))
    return exported
