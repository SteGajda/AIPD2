import numpy as np

from framing import frame_signal
from windows import apply_window


EPS = 1e-12


def compute_spectrogram(
    signal,
    sample_rate,
    frame_ms=20.0,
    hop_ms=10.0,
    window_name="hann",
):
    signal = np.asarray(signal, dtype=float).reshape(-1)
    sample_rate = int(sample_rate)

    if sample_rate <= 0:
        raise ValueError("sample_rate musi być dodatni.")

    frames, times_sec = frame_signal(
        signal=signal,
        sample_rate=sample_rate,
        frame_ms=frame_ms,
        hop_ms=hop_ms,
    )

    if frames.size == 0:
        empty = np.array([], dtype=float)
        return {
            "times_sec": empty,
            "frequencies_hz": empty,
            "power": np.zeros((0, 0), dtype=float),
            "power_db": np.zeros((0, 0), dtype=float),
        }

    frame_length = frames.shape[1]
    frequencies_hz = np.fft.rfftfreq(frame_length, d=1.0 / sample_rate)

    power_rows = []
    power_db_rows = []

    for frame in frames:
        frame_without_dc = frame - np.mean(frame)
        windowed_frame = apply_window(frame_without_dc, window_name)

        fft_values = np.fft.rfft(windowed_frame)
        magnitude = np.abs(fft_values)
        power = magnitude ** 2
        power_db = 10.0 * np.log10(power + EPS)

        power_rows.append(power)
        power_db_rows.append(power_db)

    return {
        "times_sec": np.asarray(times_sec, dtype=float),
        "frequencies_hz": np.asarray(frequencies_hz, dtype=float),
        "power": np.asarray(power_rows, dtype=float),
        "power_db": np.asarray(power_db_rows, dtype=float),
    }