import numpy as np


def ms_to_samples(ms: float, sample_rate: int) -> int:
    return max(1, int(round(ms * sample_rate / 1000.0)))


def frame_signal(signal: np.ndarray, sample_rate: int, frame_ms: float, hop_ms: float):
    frame_length = ms_to_samples(frame_ms, sample_rate)
    hop_length = ms_to_samples(hop_ms, sample_rate)

    if signal.size == 0:
        frames = np.zeros((1, frame_length), dtype=np.float64)
        frame_times = np.array([frame_length / (2.0 * sample_rate)], dtype=np.float64)
        return frames, frame_times

    if signal.size <= frame_length:
        num_frames = 1
    else:
        num_frames = int(np.ceil((signal.size - frame_length) / hop_length)) + 1

    total_length = (num_frames - 1) * hop_length + frame_length
    pad_length = max(0, total_length - signal.size)
    padded_signal = np.pad(signal, (0, pad_length), mode="constant")

    frames = np.zeros((num_frames, frame_length), dtype=np.float64)
    frame_times = np.zeros(num_frames, dtype=np.float64)

    for i in range(num_frames):
        start = i * hop_length
        end = start + frame_length
        frames[i] = padded_signal[start:end]
        center = start + frame_length / 2.0
        frame_times[i] = center / sample_rate

    return frames, frame_times