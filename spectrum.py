import numpy as np

from windows import apply_window


EPS = 1e-12


def select_signal_fragment(
    signal: np.ndarray,
    sample_rate: int,
    start_sec: float,
    length_ms: float,
) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float64).reshape(-1)
    sample_rate = int(sample_rate)

    if signal.size == 0:
        return np.array([], dtype=np.float64)
    if sample_rate <= 0:
        raise ValueError("sample_rate musi być dodatni.")

    start_sec = max(0.0, float(start_sec))
    length_ms = max(0.0, float(length_ms))

    start_sample = int(round(start_sec * sample_rate))
    length_samples = int(round((length_ms / 1000.0) * sample_rate))

    if length_samples <= 0:
        return np.array([], dtype=np.float64)
    if start_sample >= signal.size:
        return np.array([], dtype=np.float64)

    end_sample = min(signal.size, start_sample + length_samples)
    return signal[start_sample:end_sample].copy()


def compute_fft_spectrum(
    signal_fragment: np.ndarray,
    sample_rate: int,
    window_name: str = "hann",
):
    signal_fragment = np.asarray(signal_fragment, dtype=np.float64).reshape(-1)
    sample_rate = int(sample_rate)

    if sample_rate <= 0:
        raise ValueError("sample_rate musi być dodatni.")
    if signal_fragment.size == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty, empty

    centered_fragment = signal_fragment - np.mean(signal_fragment)
    windowed_fragment = apply_window(centered_fragment, window_name)

    n = windowed_fragment.size
    fft_values = np.fft.rfft(windowed_fragment)
    frequencies_hz = np.fft.rfftfreq(n, d=1.0 / sample_rate)

    magnitude = np.abs(fft_values) / n
    if n > 1:
        if n % 2 == 0:
            magnitude[1:-1] *= 2.0
        else:
            magnitude[1:] *= 2.0

    power = magnitude ** 2
    power_db = 10.0 * np.log10(power + EPS)

    return frequencies_hz, magnitude, power, power_db