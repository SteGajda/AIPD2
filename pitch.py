import numpy as np
from models import AnalysisConfig


EPS = 1e-12


def lag_bounds(sample_rate: int, f0_min_hz: float, f0_max_hz: float, frame_length: int):
    lag_min = max(1, int(np.floor(sample_rate / f0_max_hz)))
    lag_max = min(frame_length - 1, int(np.ceil(sample_rate / f0_min_hz)))

    if lag_min > lag_max:
        lag_min, lag_max = 1, max(1, frame_length - 1)

    return lag_min, lag_max


def estimate_f0_autocorr(
    frame: np.ndarray,
    sample_rate: int,
    f0_min_hz: float,
    f0_max_hz: float,
):
    n = frame.size
    if n < 2:
        return np.nan, None, 0.0

    x = frame.astype(np.float64)
    x = x - np.mean(x)

    energy0 = np.sum(x * x)
    if energy0 <= EPS:
        return np.nan, None, 0.0

    lag_min, lag_max = lag_bounds(sample_rate, f0_min_hz, f0_max_hz, n)

    best_lag = None
    best_value = -np.inf

    for lag in range(lag_min, lag_max + 1):
        value = np.sum(x[:-lag] * x[lag:])
        value = value / (energy0 + EPS)

        if value > best_value:
            best_value = value
            best_lag = lag

    if best_lag is None or best_value <= 0.0:
        return np.nan, None, 0.0

    f0 = sample_rate / best_lag
    return float(f0), int(best_lag), float(best_value)


def estimate_f0_amdf(
    frame: np.ndarray,
    sample_rate: int,
    f0_min_hz: float,
    f0_max_hz: float,
):
    n = frame.size
    if n < 2:
        return np.nan, None, 0.0

    x = frame.astype(np.float64)
    x = x - np.mean(x)

    lag_min, lag_max = lag_bounds(sample_rate, f0_min_hz, f0_max_hz, n)

    amdf_values = []
    lag_values = []

    for lag in range(lag_min, lag_max + 1):
        diff = np.mean(np.abs(x[:-lag] - x[lag:]))
        amdf_values.append(diff)
        lag_values.append(lag)

    if not amdf_values:
        return np.nan, None, 0.0

    amdf_values = np.array(amdf_values, dtype=np.float64)
    lag_values = np.array(lag_values, dtype=np.int32)

    max_val = np.max(amdf_values)
    if max_val <= EPS:
        return np.nan, None, 0.0

    amdf_norm = amdf_values / (max_val + EPS)
    best_idx = int(np.argmin(amdf_norm))
    best_lag = int(lag_values[best_idx])
    best_min = float(amdf_norm[best_idx])

    confidence = 1.0 - best_min
    if confidence < 0.0:
        confidence = 0.0

    f0 = sample_rate / best_lag
    return float(f0), best_lag, float(confidence)


def estimate_pitch_tracks(
    frames: np.ndarray,
    sample_rate: int,
    config: AnalysisConfig,
    volumes: np.ndarray,
    zcrs: np.ndarray,
    silent_mask: np.ndarray,
):
    num_frames = frames.shape[0]

    f0_autocorr = np.full(num_frames, np.nan, dtype=np.float64)
    f0_amdf = np.full(num_frames, np.nan, dtype=np.float64)

    autocorr_confidence = np.zeros(num_frames, dtype=np.float64)
    amdf_confidence = np.zeros(num_frames, dtype=np.float64)

    voiced_mask = np.zeros(num_frames, dtype=bool)

    max_volume = float(np.max(volumes)) if volumes.size > 0 else 0.0
    voiced_volume_threshold = max(
        config.silence_volume_threshold,
        config.voiced_volume_ratio_to_max * max_volume,
    )

    for i in range(num_frames):
        frame = frames[i]

        f0_ac, lag_ac, conf_ac = estimate_f0_autocorr(
            frame=frame,
            sample_rate=sample_rate,
            f0_min_hz=config.f0_min_hz,
            f0_max_hz=config.f0_max_hz,
        )

        f0_md, lag_md, conf_md = estimate_f0_amdf(
            frame=frame,
            sample_rate=sample_rate,
            f0_min_hz=config.f0_min_hz,
            f0_max_hz=config.f0_max_hz,
        )

        autocorr_confidence[i] = conf_ac
        amdf_confidence[i] = conf_md

        volume_ok = volumes[i] >= voiced_volume_threshold
        zcr_ok = zcrs[i] <= config.voiced_zcr_threshold
        pitch_ok = (
            conf_ac >= config.autocorr_peak_threshold
            or conf_md >= config.amdf_conf_threshold
        )

        is_voiced = (not silent_mask[i]) and volume_ok and zcr_ok and pitch_ok
        voiced_mask[i] = is_voiced

        if is_voiced:
            if conf_ac >= config.autocorr_peak_threshold:
                f0_autocorr[i] = f0_ac

            if conf_md >= config.amdf_conf_threshold:
                f0_amdf[i] = f0_md

    return (
        f0_autocorr,
        f0_amdf,
        autocorr_confidence,
        amdf_confidence,
        voiced_mask,
        voiced_volume_threshold,
    )