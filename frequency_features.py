import numpy as np

from windows import apply_window


EPS = 1e-12


def compute_frame_power_spectrum(frame, sample_rate, window_name="hann"):
    frame = np.asarray(frame, dtype=float)

    if frame.size == 0:
        return {
            "frequencies_hz": np.array([], dtype=float),
            "magnitude": np.array([], dtype=float),
            "power": np.array([], dtype=float),
            "power_db": np.array([], dtype=float),
        }

    frame_without_dc = frame - np.mean(frame)
    windowed_frame = apply_window(frame_without_dc, window_name)

    fft_values = np.fft.rfft(windowed_frame)
    frequencies_hz = np.fft.rfftfreq(len(windowed_frame), d=1.0 / sample_rate)

    magnitude = np.abs(fft_values)
    power = magnitude ** 2
    power_db = 10.0 * np.log10(power + EPS)

    return {
        "frequencies_hz": frequencies_hz,
        "magnitude": magnitude,
        "power": power,
        "power_db": power_db,
    }


def spectral_centroid(frequencies_hz, power):
    frequencies_hz = np.asarray(frequencies_hz, dtype=float)
    power = np.asarray(power, dtype=float)

    power_sum = np.sum(power)

    if power_sum <= EPS:
        return 0.0

    return float(np.sum(frequencies_hz * power) / power_sum)


def effective_bandwidth(frequencies_hz, power, centroid_hz=None):
    frequencies_hz = np.asarray(frequencies_hz, dtype=float)
    power = np.asarray(power, dtype=float)

    power_sum = np.sum(power)

    if power_sum <= EPS:
        return 0.0

    if centroid_hz is None:
        centroid_hz = spectral_centroid(frequencies_hz, power)

    variance = np.sum(((frequencies_hz - centroid_hz) ** 2) * power) / power_sum
    bandwidth = np.sqrt(variance)

    return float(bandwidth)


def spectral_flatness_measure(power):
    power = np.asarray(power, dtype=float)

    if power.size == 0:
        return 0.0

    safe_power = power + EPS

    geometric_mean = np.exp(np.mean(np.log(safe_power)))
    arithmetic_mean = np.mean(safe_power)

    if arithmetic_mean <= EPS:
        return 0.0

    return float(geometric_mean / arithmetic_mean)


def spectral_crest_factor(power):
    power = np.asarray(power, dtype=float)

    if power.size == 0:
        return 0.0

    mean_power = np.mean(power)

    if mean_power <= EPS:
        return 0.0

    return float(np.max(power) / mean_power)


def compute_frequency_features_from_spectrum(frequencies_hz, power):
    frequencies_hz = np.asarray(frequencies_hz, dtype=float)
    power = np.asarray(power, dtype=float)

    centroid_hz = spectral_centroid(frequencies_hz, power)
    bandwidth_hz = effective_bandwidth(frequencies_hz, power, centroid_hz)
    flatness = spectral_flatness_measure(power)
    crest_factor = spectral_crest_factor(power)

    return {
        "spectral_centroid_hz": centroid_hz,
        "effective_bandwidth_hz": bandwidth_hz,
        "spectral_flatness": flatness,
        "spectral_crest_factor": crest_factor,
    }


def compute_frequency_features_for_frame(frame, sample_rate, window_name="hann"):
    spectrum = compute_frame_power_spectrum(
        frame=frame,
        sample_rate=sample_rate,
        window_name=window_name,
    )

    features = compute_frequency_features_from_spectrum(
        frequencies_hz=spectrum["frequencies_hz"],
        power=spectrum["power"],
    )

    return features


def compute_frequency_features_for_frames(frames, sample_rate, window_name="hann"):
    frames = np.asarray(frames, dtype=float)

    if frames.size == 0:
        return {
            "spectral_centroid_hz": np.array([], dtype=float),
            "effective_bandwidth_hz": np.array([], dtype=float),
            "spectral_flatness": np.array([], dtype=float),
            "spectral_crest_factor": np.array([], dtype=float),
        }

    if frames.ndim == 1:
        frames = frames.reshape(1, -1)

    spectral_centroids = []
    effective_bandwidths = []
    spectral_flatness_values = []
    spectral_crest_factors = []

    for frame in frames:
        features = compute_frequency_features_for_frame(
            frame=frame,
            sample_rate=sample_rate,
            window_name=window_name,
        )

        spectral_centroids.append(features["spectral_centroid_hz"])
        effective_bandwidths.append(features["effective_bandwidth_hz"])
        spectral_flatness_values.append(features["spectral_flatness"])
        spectral_crest_factors.append(features["spectral_crest_factor"])

    return {
        "spectral_centroid_hz": np.asarray(spectral_centroids, dtype=float),
        "effective_bandwidth_hz": np.asarray(effective_bandwidths, dtype=float),
        "spectral_flatness": np.asarray(spectral_flatness_values, dtype=float),
        "spectral_crest_factor": np.asarray(spectral_crest_factors, dtype=float),
    }