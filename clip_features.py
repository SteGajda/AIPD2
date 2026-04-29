from typing import Dict
import numpy as np


EPS = 1e-12


def safe_mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size > 0 else 0.0


def safe_std(values: np.ndarray) -> float:
    return float(np.std(values)) if values.size > 0 else 0.0


def moving_average_same(values: np.ndarray, window_size: int) -> np.ndarray:
    if values.size == 0:
        return np.array([], dtype=np.float64)
    window_size = max(1, int(window_size))
    kernel = np.ones(window_size, dtype=np.float64) / float(window_size)
    full = np.convolve(values, kernel, mode="full")
    start = (window_size - 1) // 2
    end = start + values.size
    return full[start:end]


def compute_vstd(volumes: np.ndarray) -> float:
    if volumes.size == 0:
        return 0.0
    vmax = float(np.max(volumes))
    if vmax <= EPS:
        return 0.0
    return float(np.std(volumes) / vmax)


def compute_vdr(volumes: np.ndarray) -> float:
    if volumes.size == 0:
        return 0.0
    vmax = float(np.max(volumes))
    vmin = float(np.min(volumes))
    if vmax <= EPS:
        return 0.0
    return float((vmax - vmin) / vmax)


def local_extrema(values: np.ndarray) -> np.ndarray:
    if values.size < 3:
        return np.array([], dtype=np.float64)
    extrema = []
    for i in range(1, values.size - 1):
        prev_v = values[i - 1]
        curr_v = values[i]
        next_v = values[i + 1]
        is_peak = curr_v >= prev_v and curr_v > next_v
        is_valley = curr_v <= prev_v and curr_v < next_v
        if is_peak or is_valley:
            extrema.append(curr_v)
    if not extrema:
        return np.array([], dtype=np.float64)
    return np.asarray(extrema, dtype=np.float64)


def compute_vu(volumes: np.ndarray) -> float:
    """
    Bezpieczne założenie projektowe:
    VU liczymy jako średnią bezwzględną różnicę kolejnych lokalnych ekstremów
    konturu głośności, znormalizowaną przez maksymalną głośność w klipie.
    """
    if volumes.size == 0:
        return 0.0
    vmax = float(np.max(volumes))
    if vmax <= EPS:
        return 0.0

    smoothed = moving_average_same(volumes, 3)
    extrema = local_extrema(smoothed)
    if extrema.size < 2:
        return 0.0

    diffs = np.abs(np.diff(extrema))
    return float(np.mean(diffs) / vmax)


def compute_lster(stes: np.ndarray, frames_per_second: float) -> float:
    if stes.size == 0:
        return 0.0
    window_size = max(1, int(round(frames_per_second)))
    avg_ste = moving_average_same(stes, window_size)
    mask = stes < (0.5 * avg_ste)
    return float(np.mean(mask))


def frame_energy_entropy(frame: np.ndarray, n_subframes: int = 10) -> float:
    if frame.size == 0:
        return 0.0

    n_subframes = max(1, int(n_subframes))
    sub_len = frame.size // n_subframes
    if sub_len <= 0:
        return 0.0

    trimmed = frame[: sub_len * n_subframes]
    subframes = trimmed.reshape(n_subframes, sub_len)
    energies = np.sum(subframes ** 2, axis=1).astype(np.float64)
    total = float(np.sum(energies))
    if total <= EPS:
        return 0.0

    probs = energies / total
    probs = np.clip(probs, EPS, None)
    return float(-np.sum(probs * np.log2(probs)))


def compute_energy_entropy(frames: np.ndarray, n_subframes: int = 10) -> float:
    if frames.shape[0] == 0:
        return 0.0
    values = np.zeros(frames.shape[0], dtype=np.float64)
    for i in range(frames.shape[0]):
        values[i] = frame_energy_entropy(frames[i], n_subframes=n_subframes)
    return float(np.mean(values))


def compute_zstd(zcrs: np.ndarray) -> float:
    if zcrs.size == 0:
        return 0.0
    return float(np.std(zcrs))


def compute_hzcrr(zcrs: np.ndarray, frames_per_second: float) -> float:
    if zcrs.size == 0:
        return 0.0
    window_size = max(1, int(round(frames_per_second)))
    avg_zcr = moving_average_same(zcrs, window_size)
    mask = zcrs > (1.5 * avg_zcr)
    return float(np.mean(mask))


def compute_pause_ratio(silent_mask: np.ndarray) -> float:
    return float(np.mean(silent_mask)) if silent_mask.size > 0 else 0.0


def compute_crest_factor(signal: np.ndarray) -> float:
    if signal.size == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(signal ** 2)))
    peak = float(np.max(np.abs(signal)))
    if rms <= EPS:
        return 0.0
    return peak / rms


def compute_clip_features(
    signal: np.ndarray,
    frames: np.ndarray,
    volumes: np.ndarray,
    stes: np.ndarray,
    zcrs: np.ndarray,
    silent_mask: np.ndarray,
    voiced_mask: np.ndarray,
    frame_hop_sec: float,
    entropy_subframes: int = 10,
) -> Dict[str, float]:
    frames_per_second = 1.0 / frame_hop_sec if frame_hop_sec > 0 else 0.0

    return {
        "volume_mean": safe_mean(volumes),
        "volume_std": safe_std(volumes),
        "ste_mean": safe_mean(stes),
        "ste_std": safe_std(stes),
        "zcr_mean": safe_mean(zcrs),
        "zcr_std_raw": safe_std(zcrs),
        "VSTD": compute_vstd(volumes),
        "VDR": compute_vdr(volumes),
        "VU": compute_vu(volumes),
        "LSTER": compute_lster(stes, frames_per_second),
        "EnergyEntropy": compute_energy_entropy(frames, entropy_subframes),
        "ZSTD": compute_zstd(zcrs),
        "HZCRR": compute_hzcrr(zcrs, frames_per_second),
        "PauseRatio": compute_pause_ratio(silent_mask),
        "VoicedRatio": float(np.mean(voiced_mask)) if voiced_mask.size > 0 else 0.0,
        "CrestFactor": compute_crest_factor(signal),
        "FrameCount": int(frames.shape[0]),
    }
