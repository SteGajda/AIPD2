import numpy as np


def sign_no_zero(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, 1.0, -1.0)


def compute_volume(frame: np.ndarray) -> float:
    if frame.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(frame ** 2)))


def compute_ste(frame: np.ndarray) -> float:
    if frame.size == 0:
        return 0.0
    return float(np.mean(frame ** 2))


def compute_zcr(frame: np.ndarray) -> float:
    n = frame.size
    if n < 2:
        return 0.0

    signs = sign_no_zero(frame)
    diff_sum = np.sum(np.abs(signs[1:] - signs[:-1]))
    zcr = diff_sum / (2.0 * n)
    return float(zcr)


def compute_frame_features(frames: np.ndarray):
    num_frames = frames.shape[0]

    volumes = np.zeros(num_frames, dtype=np.float64)
    stes = np.zeros(num_frames, dtype=np.float64)
    zcrs = np.zeros(num_frames, dtype=np.float64)

    for i in range(num_frames):
        frame = frames[i]
        volumes[i] = compute_volume(frame)
        stes[i] = compute_ste(frame)
        zcrs[i] = compute_zcr(frame)

    return volumes, stes, zcrs


def detect_silence(
    volumes: np.ndarray,
    zcrs: np.ndarray,
    volume_threshold: float,
    zcr_threshold: float,
) -> np.ndarray:
    return (volumes < volume_threshold) & (zcrs < zcr_threshold)