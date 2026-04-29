import numpy as np

from windows import apply_window


EPS = 1e-12

MIN_CEPSTRUM_CONFIDENCE = 1.10
CANDIDATE_RELATIVE_THRESHOLD = 0.25
SMOOTH_WINDOW_SIZE = 5
REFERENCE_LOG_PENALTY = 2.75


def compute_real_cepstrum(
    signal_fragment,
    sample_rate,
    window_name="hann",
):
    signal_fragment = np.asarray(signal_fragment, dtype=float).reshape(-1)
    sample_rate = int(sample_rate)

    if sample_rate <= 0:
        raise ValueError("sample_rate musi być dodatni.")

    if signal_fragment.size == 0:
        empty = np.array([], dtype=float)
        return empty, empty

    centered = signal_fragment - np.mean(signal_fragment)
    windowed = apply_window(centered, window_name)

    fft_values = np.fft.fft(windowed)
    magnitude = np.abs(fft_values)
    log_magnitude = np.log(magnitude + EPS)

    cepstrum_complex = np.fft.ifft(log_magnitude)
    cepstrum_values = np.abs(np.real(cepstrum_complex))
    quefrency_sec = np.arange(cepstrum_values.size, dtype=float) / sample_rate

    return quefrency_sec, cepstrum_values


def smooth_values(values, window_size=5):
    values = np.asarray(values, dtype=float)

    if values.size < window_size or window_size <= 1:
        return values.copy()

    kernel = np.ones(window_size, dtype=float) / float(window_size)
    return np.convolve(values, kernel, mode="same")


def local_maxima_indices(values):
    values = np.asarray(values, dtype=float)

    if values.size == 0:
        return np.array([], dtype=int)

    if values.size < 3:
        return np.array([int(np.argmax(values))], dtype=int)

    candidates = []

    for i in range(1, values.size - 1):
        if values[i] >= values[i - 1] and values[i] >= values[i + 1]:
            candidates.append(i)

    if not candidates:
        candidates.append(int(np.argmax(values)))

    return np.asarray(candidates, dtype=int)


def quefrency_bounds(sample_rate, frame_length, f0_min_hz, f0_max_hz):
    sample_rate = int(sample_rate)
    frame_length = int(frame_length)
    f0_min_hz = float(f0_min_hz)
    f0_max_hz = float(f0_max_hz)

    if sample_rate <= 0:
        raise ValueError("sample_rate musi być dodatni.")

    if frame_length <= 1:
        return 0, 0

    if f0_min_hz <= 0.0 or f0_max_hz <= 0.0:
        raise ValueError("Zakres F0 musi być dodatni.")

    if f0_min_hz > f0_max_hz:
        f0_min_hz, f0_max_hz = f0_max_hz, f0_min_hz

    min_quefrency = 1.0 / f0_max_hz
    max_quefrency = 1.0 / f0_min_hz

    min_index = int(np.ceil(min_quefrency * sample_rate))
    max_index = int(np.floor(max_quefrency * sample_rate))

    min_index = max(1, min_index)
    max_index = min(frame_length - 1, max_index)

    if min_index > max_index:
        return 0, 0

    return min_index, max_index


def is_valid_reference(reference_f0_hz, f0_min_hz, f0_max_hz):
    if reference_f0_hz is None:
        return False

    try:
        reference_f0_hz = float(reference_f0_hz)
    except (TypeError, ValueError):
        return False

    if not np.isfinite(reference_f0_hz):
        return False

    if reference_f0_hz <= 0.0:
        return False

    return float(f0_min_hz) <= reference_f0_hz <= float(f0_max_hz)


def choose_cepstrum_peak_index(
    cepstrum_values,
    quefrency_sec,
    min_index,
    max_index,
    f0_min_hz,
    f0_max_hz,
    reference_f0_hz=None,
):
    search_values = cepstrum_values[min_index:max_index + 1]

    if search_values.size == 0:
        return None, 0.0

    smoothed = smooth_values(search_values, window_size=SMOOTH_WINDOW_SIZE)

    max_value = float(np.max(smoothed))
    mean_value = float(np.mean(np.abs(search_values)))

    if max_value <= EPS:
        return None, 0.0

    local_candidates = local_maxima_indices(smoothed)

    threshold = CANDIDATE_RELATIVE_THRESHOLD * max_value
    local_candidates = local_candidates[smoothed[local_candidates] >= threshold]

    if local_candidates.size == 0:
        local_candidates = np.array([int(np.argmax(smoothed))], dtype=int)

    absolute_candidates = local_candidates + min_index

    candidate_scores = []

    has_reference = is_valid_reference(reference_f0_hz, f0_min_hz, f0_max_hz)

    for absolute_index, local_index in zip(absolute_candidates, local_candidates):
        q = float(quefrency_sec[absolute_index])

        if q <= EPS:
            continue

        candidate_f0 = 1.0 / q

        if candidate_f0 < float(f0_min_hz) or candidate_f0 > float(f0_max_hz):
            continue

        peak_value = float(smoothed[local_index])
        prominence = peak_value / (mean_value + EPS)

        score = prominence

        if has_reference:
            reference_f0_hz = float(reference_f0_hz)

            log_distance = abs(np.log((candidate_f0 + EPS) / (reference_f0_hz + EPS)))

            score = score - REFERENCE_LOG_PENALTY * log_distance

            if 0.80 * reference_f0_hz <= candidate_f0 <= 1.25 * reference_f0_hz:
                score += 1.25
            elif 0.65 * reference_f0_hz <= candidate_f0 <= 1.55 * reference_f0_hz:
                score += 0.50

        candidate_scores.append((score, absolute_index, prominence))

    if not candidate_scores:
        return None, 0.0

    candidate_scores.sort(key=lambda item: item[0], reverse=True)

    _, peak_index, confidence = candidate_scores[0]

    return int(peak_index), float(confidence)


def estimate_f0_cepstrum(
    frame,
    sample_rate,
    f0_min_hz,
    f0_max_hz,
    window_name="hann",
    reference_f0_hz=None,
):
    frame = np.asarray(frame, dtype=float).reshape(-1)

    if frame.size < 2:
        return np.nan, None, 0.0

    quefrency_sec, cepstrum_values = compute_real_cepstrum(
        signal_fragment=frame,
        sample_rate=sample_rate,
        window_name=window_name,
    )

    min_index, max_index = quefrency_bounds(
        sample_rate=sample_rate,
        frame_length=cepstrum_values.size,
        f0_min_hz=f0_min_hz,
        f0_max_hz=f0_max_hz,
    )

    if min_index == 0 and max_index == 0:
        return np.nan, None, 0.0

    peak_index, confidence = choose_cepstrum_peak_index(
        cepstrum_values=cepstrum_values,
        quefrency_sec=quefrency_sec,
        min_index=min_index,
        max_index=max_index,
        f0_min_hz=f0_min_hz,
        f0_max_hz=f0_max_hz,
        reference_f0_hz=reference_f0_hz,
    )

    if peak_index is None:
        return np.nan, None, 0.0

    if confidence < MIN_CEPSTRUM_CONFIDENCE:
        return np.nan, peak_index, confidence

    best_quefrency = float(quefrency_sec[peak_index])

    if best_quefrency <= EPS:
        return np.nan, peak_index, confidence

    f0_hz = 1.0 / best_quefrency

    if f0_hz < float(f0_min_hz) or f0_hz > float(f0_max_hz):
        return np.nan, peak_index, confidence

    return float(f0_hz), int(peak_index), float(confidence)


def estimate_f0_cepstrum_tracks(
    frames,
    sample_rate,
    f0_min_hz,
    f0_max_hz,
    window_name="hann",
    valid_mask=None,
    reference_f0_hz=None,
):
    frames = np.asarray(frames, dtype=float)

    if frames.size == 0:
        return {
            "f0_cepstrum_hz": np.array([], dtype=float),
            "cepstrum_confidence": np.array([], dtype=float),
            "cepstrum_peak_indices": np.array([], dtype=int),
        }

    if frames.ndim == 1:
        frames = frames.reshape(1, -1)

    num_frames = frames.shape[0]
    f0_values = np.full(num_frames, np.nan, dtype=float)
    confidence_values = np.zeros(num_frames, dtype=float)
    peak_indices = np.full(num_frames, -1, dtype=int)

    if valid_mask is None:
        valid_mask = np.ones(num_frames, dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.size != num_frames:
            valid_mask = np.ones(num_frames, dtype=bool)

    if reference_f0_hz is None:
        reference_f0_hz = np.full(num_frames, np.nan, dtype=float)
    else:
        reference_f0_hz = np.asarray(reference_f0_hz, dtype=float)
        if reference_f0_hz.size != num_frames:
            reference_f0_hz = np.full(num_frames, np.nan, dtype=float)

    previous_valid_f0 = np.nan

    for i in range(num_frames):
        if not valid_mask[i]:
            continue

        reference = reference_f0_hz[i]

        if not is_valid_reference(reference, f0_min_hz, f0_max_hz):
            reference = previous_valid_f0

        f0_hz, peak_index, confidence = estimate_f0_cepstrum(
            frame=frames[i],
            sample_rate=sample_rate,
            f0_min_hz=f0_min_hz,
            f0_max_hz=f0_max_hz,
            window_name=window_name,
            reference_f0_hz=reference,
        )

        f0_values[i] = f0_hz
        confidence_values[i] = confidence

        if peak_index is not None:
            peak_indices[i] = peak_index

        if np.isfinite(f0_hz):
            previous_valid_f0 = f0_hz

    return {
        "f0_cepstrum_hz": f0_values,
        "cepstrum_confidence": confidence_values,
        "cepstrum_peak_indices": peak_indices,
    }