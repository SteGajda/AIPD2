import numpy as np


VALID_WINDOW_NAMES = (
    "rectangular",
    "triangular",
    "hamming",
    "hann",
    "blackman",
)


def _validate_length(n):
    n = int(n)

    if n < 0:
        raise ValueError("Długość okna nie może być ujemna.")

    return n


def window_rectangular(n):
    n = _validate_length(n)

    if n == 0:
        return np.array([], dtype=float)

    return np.ones(n, dtype=float)


def window_triangular(n):
    n = _validate_length(n)

    if n == 0:
        return np.array([], dtype=float)

    if n == 1:
        return np.ones(1, dtype=float)

    samples = np.arange(n, dtype=float)
    center = (n - 1) / 2.0
    half_width = (n - 1) / 2.0

    window = 1.0 - np.abs((samples - center) / half_width)
    return window.astype(float)


def window_hamming(n):
    n = _validate_length(n)

    if n == 0:
        return np.array([], dtype=float)

    if n == 1:
        return np.ones(1, dtype=float)

    alpha = 25.0 / 46.0
    beta = 21.0 / 46.0

    samples = np.arange(n, dtype=float)
    window = alpha - beta * np.cos(2.0 * np.pi * samples / (n - 1))

    return window.astype(float)


def window_hann(n):
    n = _validate_length(n)

    if n == 0:
        return np.array([], dtype=float)

    if n == 1:
        return np.ones(1, dtype=float)

    samples = np.arange(n, dtype=float)
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * samples / (n - 1))

    return window.astype(float)


def window_blackman(n):
    n = _validate_length(n)

    if n == 0:
        return np.array([], dtype=float)

    if n == 1:
        return np.ones(1, dtype=float)

    samples = np.arange(n, dtype=float)

    a0 = 0.42
    a1 = 0.50
    a2 = 0.08

    window = (
        a0
        - a1 * np.cos(2.0 * np.pi * samples / (n - 1))
        + a2 * np.cos(4.0 * np.pi * samples / (n - 1))
    )

    return window.astype(float)


def get_window(name, n):
    if not isinstance(name, str):
        raise TypeError("Nazwa okna musi być tekstem.")

    if name == "rectangular":
        return window_rectangular(n)

    if name == "triangular":
        return window_triangular(n)

    if name == "hamming":
        return window_hamming(n)

    if name == "hann":
        return window_hann(n)

    if name == "blackman":
        return window_blackman(n)

    raise ValueError(
        "Nieobsługiwane okno FFT: "
        + str(name)
        + ". Dozwolone wartości: rectangular, triangular, hamming, hann, blackman."
    )


def apply_window(frame, window_name):
    frame = np.asarray(frame, dtype=float)
    window = get_window(window_name, len(frame))

    return frame * window