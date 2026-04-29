import os
import numpy as np

from audio_io import load_wav
from framing import frame_signal
from features import compute_frame_features, detect_silence
from pitch import estimate_pitch_tracks
from clip_features import compute_clip_features
from classifier import classify_speech_music, merge_labeled_segments, overall_label_from_windows
from models import AnalysisConfig, AnalysisResult, ClipWindowResult
from spectrum import select_signal_fragment, compute_fft_spectrum
from windows import get_window
from frequency_features import compute_frequency_features_for_frames
from spectrogram import compute_spectrogram
from cepstrum import compute_real_cepstrum, estimate_f0_cepstrum_tracks


def safe_mean(values: np.ndarray):
    values = np.asarray(values, dtype=np.float64)
    valid = values[~np.isnan(values)]
    if valid.size == 0:
        return None
    return float(np.mean(valid))


def safe_median(values: np.ndarray):
    values = np.asarray(values, dtype=np.float64)
    valid = values[~np.isnan(values)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def safe_min(values: np.ndarray):
    values = np.asarray(values, dtype=np.float64)
    valid = values[~np.isnan(values)]
    if valid.size == 0:
        return None
    return float(np.min(valid))


def safe_max(values: np.ndarray):
    values = np.asarray(values, dtype=np.float64)
    valid = values[~np.isnan(values)]
    if valid.size == 0:
        return None
    return float(np.max(valid))


def build_f0_reference_track(f0_autocorr: np.ndarray, f0_amdf: np.ndarray):
    f0_autocorr = np.asarray(f0_autocorr, dtype=np.float64)
    f0_amdf = np.asarray(f0_amdf, dtype=np.float64)

    n = min(f0_autocorr.size, f0_amdf.size)
    reference = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        values = []

        if np.isfinite(f0_autocorr[i]):
            values.append(float(f0_autocorr[i]))

        if np.isfinite(f0_amdf[i]):
            values.append(float(f0_amdf[i]))

        if values:
            reference[i] = float(np.median(values))

    return reference


def clip_frame_ranges(frame_times: np.ndarray, clip_sec: float, clip_hop_sec: float):
    if frame_times.size == 0:
        return []

    start_times = []
    final_end = float(frame_times[-1])
    start = 0.0

    while start <= final_end:
        end = start + clip_sec
        mask = (frame_times >= start) & (frame_times < end)
        indices = np.where(mask)[0]
        if indices.size > 0:
            start_times.append((start, end, indices))
        start += clip_hop_sec

    if not start_times:
        start_times.append((0.0, max(clip_sec, final_end), np.arange(frame_times.size)))

    return start_times


def analyze_audio_file(file_path: str, config: AnalysisConfig | None = None) -> AnalysisResult:
    if config is None:
        config = AnalysisConfig()

    audio = load_wav(file_path)

    frames, frame_times = frame_signal(
        signal=audio.signal,
        sample_rate=audio.sample_rate,
        frame_ms=config.frame_ms,
        hop_ms=config.hop_ms,
    )

    volumes, stes, zcrs = compute_frame_features(frames)

    silent_mask = detect_silence(
        volumes=volumes,
        zcrs=zcrs,
        volume_threshold=config.silence_volume_threshold,
        zcr_threshold=config.silence_zcr_threshold,
    )

    (
        f0_autocorr,
        f0_amdf,
        autocorr_confidence,
        amdf_confidence,
        voiced_mask,
        voiced_volume_threshold,
    ) = estimate_pitch_tracks(
        frames=frames,
        sample_rate=audio.sample_rate,
        config=config,
        volumes=volumes,
        zcrs=zcrs,
        silent_mask=silent_mask,
    )

    frequency_features = compute_frequency_features_for_frames(
        frames=frames,
        sample_rate=audio.sample_rate,
        window_name=config.frequency_window_name,
    )

    spectral_centroid_hz = frequency_features["spectral_centroid_hz"]
    effective_bandwidth_hz = frequency_features["effective_bandwidth_hz"]
    spectral_flatness = frequency_features["spectral_flatness"]
    spectral_crest_factor = frequency_features["spectral_crest_factor"]

    f0_reference_track = build_f0_reference_track(
        f0_autocorr=f0_autocorr,
        f0_amdf=f0_amdf,
    )

    cepstrum_track = estimate_f0_cepstrum_tracks(
        frames=frames,
        sample_rate=audio.sample_rate,
        f0_min_hz=config.f0_min_hz,
        f0_max_hz=config.f0_max_hz,
        window_name=config.frequency_window_name,
        valid_mask=voiced_mask,
        reference_f0_hz=f0_reference_track,
    )

    f0_cepstrum = cepstrum_track["f0_cepstrum_hz"]
    cepstrum_confidence = cepstrum_track["cepstrum_confidence"]
    cepstrum_peak_indices = cepstrum_track["cepstrum_peak_indices"]

    signal_time = np.arange(audio.signal.size, dtype=np.float64) / audio.sample_rate
    frame_hop_sec = config.hop_ms / 1000.0

    selected_fragment_raw = select_signal_fragment(
        signal=audio.signal,
        sample_rate=audio.sample_rate,
        start_sec=config.spectrum_start_sec,
        length_ms=config.spectrum_length_ms,
    )

    selected_start_sec = max(0.0, float(config.spectrum_start_sec))
    selected_start_sample = int(round(selected_start_sec * audio.sample_rate))

    if selected_fragment_raw.size > 0 and selected_start_sample < audio.signal.size:
        real_start_sec = selected_start_sample / audio.sample_rate
        selected_fragment_time = (
            real_start_sec
            + np.arange(selected_fragment_raw.size, dtype=np.float64) / audio.sample_rate
        )
    else:
        selected_fragment_time = np.array([], dtype=np.float64)

    selected_window_values = get_window(
        name=config.frequency_window_name,
        n=selected_fragment_raw.size,
    )

    if selected_fragment_raw.size > 0:
        selected_fragment_centered = selected_fragment_raw - np.mean(selected_fragment_raw)
    else:
        selected_fragment_centered = np.array([], dtype=np.float64)

    selected_fragment_windowed = selected_fragment_centered * selected_window_values

    (
        spectrum_frequencies_hz,
        spectrum_magnitude,
        spectrum_power,
        spectrum_power_db,
    ) = compute_fft_spectrum(
        signal_fragment=selected_fragment_raw,
        sample_rate=audio.sample_rate,
        window_name=config.frequency_window_name,
    )

    cepstrum_quefrency_sec, cepstrum_values = compute_real_cepstrum(
        signal_fragment=selected_fragment_raw,
        sample_rate=audio.sample_rate,
        window_name=config.frequency_window_name,
    )

    spectrogram = compute_spectrogram(
        signal=audio.signal,
        sample_rate=audio.sample_rate,
        frame_ms=config.frame_ms,
        hop_ms=config.hop_ms,
        window_name=config.frequency_window_name,
    )

    spectrogram_times_sec = spectrogram["times_sec"]
    spectrogram_frequencies_hz = spectrogram["frequencies_hz"]
    spectrogram_power = spectrogram["power"]
    spectrogram_power_db = spectrogram["power_db"]

    clip_features_global = compute_clip_features(
        signal=audio.signal,
        frames=frames,
        volumes=volumes,
        stes=stes,
        zcrs=zcrs,
        silent_mask=silent_mask,
        voiced_mask=voiced_mask,
        frame_hop_sec=frame_hop_sec,
        entropy_subframes=config.entropy_subframes,
    )

    clip_windows = []
    clip_sec = max(config.clip_ms / 1000.0, frame_hop_sec)
    clip_hop_sec = max(config.clip_hop_ms / 1000.0, frame_hop_sec)

    ranges = clip_frame_ranges(frame_times, clip_sec=clip_sec, clip_hop_sec=clip_hop_sec)
    for clip_index, (start_s, end_s, indices) in enumerate(ranges):
        start_sample = max(0, int(round(start_s * audio.sample_rate)))
        end_sample = min(audio.signal.size, int(round(end_s * audio.sample_rate)))

        local_features = compute_clip_features(
            signal=audio.signal[start_sample:end_sample],
            frames=frames[indices],
            volumes=volumes[indices],
            stes=stes[indices],
            zcrs=zcrs[indices],
            silent_mask=silent_mask[indices],
            voiced_mask=voiced_mask[indices],
            frame_hop_sec=frame_hop_sec,
            entropy_subframes=config.entropy_subframes,
        )

        label, confidence, speech_score, music_score, reasons = classify_speech_music(local_features, config)
        clip_windows.append(
            ClipWindowResult(
                clip_index=clip_index,
                start_s=float(start_s),
                end_s=float(min(end_s, audio.duration_sec)),
                label=label,
                confidence=float(confidence),
                speech_score=float(speech_score),
                music_score=float(music_score),
                reasons=reasons,
                features=local_features,
            )
        )

    merged_segments = merge_labeled_segments(clip_windows, config)
    overall_label, overall_confidence = overall_label_from_windows(clip_windows, config)

    assumptions = [
        "Klasyfikacja mowa/muzyka jest heurystyczna i korzysta wyłącznie z cech w dziedzinie czasu: LSTER, HZCRR, ZSTD, VSTD, VU, PauseRatio, VoicedRatio, EnergyEntropy.",
        "Widmo częstotliwościowe jest liczone dla wybranego fragmentu sygnału po odjęciu średniej oraz zastosowaniu funkcji okienkowej.",
        "Parametry częstotliwościowe na poziomie ramki są liczone ręcznie na podstawie widma mocy: Spectral Centroid, Effective Bandwidth, Spectral Flatness Measure oraz Spectral Crest Factor.",
        "Spektrogram jest liczony samodzielnie przez ramkowanie sygnału, okienkowanie ramek i jednostronną transformatę FFT dla każdej ramki.",
        "F0 z cepstrum jest liczone z maksimum rzeczywistego cepstrum w zakresie quefrency odpowiadającym ustawionemu zakresowi f0_min_hz - f0_max_hz.",
        "W estymacji F0 z cepstrum na poziomie ramek do wyboru stabilnego lokalnego maksimum używana jest pomocnicza referencja z metod czasowych, aby ograniczyć błędy oktawowe.",
    ]

    if spectrum_magnitude.size > 0:
        peak_index = int(np.argmax(spectrum_magnitude))
        peak_frequency_hz = float(spectrum_frequencies_hz[peak_index])
        peak_magnitude = float(spectrum_magnitude[peak_index])
        peak_power_db = float(spectrum_power_db[peak_index])
    else:
        peak_frequency_hz = None
        peak_magnitude = None
        peak_power_db = None

    if spectrogram_power_db.size > 0 and spectrogram_frequencies_hz.size > 0:
        spectrogram_peak_flat_index = int(np.argmax(spectrogram_power_db))
        spectrogram_peak_time_index, spectrogram_peak_freq_index = np.unravel_index(
            spectrogram_peak_flat_index,
            spectrogram_power_db.shape,
        )
        spectrogram_peak_frequency_hz = float(spectrogram_frequencies_hz[spectrogram_peak_freq_index])
        spectrogram_peak_time_sec = float(spectrogram_times_sec[spectrogram_peak_time_index])
        spectrogram_peak_power_db = float(spectrogram_power_db[spectrogram_peak_time_index, spectrogram_peak_freq_index])
    else:
        spectrogram_peak_frequency_hz = None
        spectrogram_peak_time_sec = None
        spectrogram_peak_power_db = None

    summary = {
        "file_name": os.path.basename(file_path),
        "duration_sec": float(audio.duration_sec),
        "sample_rate_hz": int(audio.sample_rate),
        "num_samples": int(audio.signal.size),
        "num_frames": int(frames.shape[0]),
        "frame_ms": float(config.frame_ms),
        "hop_ms": float(config.hop_ms),
        "clip_ms": float(config.clip_ms),
        "clip_hop_ms": float(config.clip_hop_ms),
        "f0_min_hz": float(config.f0_min_hz),
        "f0_max_hz": float(config.f0_max_hz),
        "silent_frames": int(np.sum(silent_mask)),
        "voiced_frames": int(np.sum(voiced_mask)),
        "silent_ratio": float(np.mean(silent_mask)) if silent_mask.size > 0 else 0.0,
        "voiced_ratio": float(np.mean(voiced_mask)) if voiced_mask.size > 0 else 0.0,
        "mean_f0_autocorr_hz": safe_mean(f0_autocorr),
        "median_f0_autocorr_hz": safe_median(f0_autocorr),
        "mean_f0_amdf_hz": safe_mean(f0_amdf),
        "median_f0_amdf_hz": safe_median(f0_amdf),
        "mean_f0_cepstrum_hz": safe_mean(f0_cepstrum),
        "median_f0_cepstrum_hz": safe_median(f0_cepstrum),
        "mean_cepstrum_confidence": safe_mean(cepstrum_confidence),
        "silence_volume_threshold": float(config.silence_volume_threshold),
        "silence_zcr_threshold": float(config.silence_zcr_threshold),
        "voiced_volume_threshold": float(voiced_volume_threshold),
        "voiced_zcr_threshold": float(config.voiced_zcr_threshold),
        "autocorr_peak_threshold": float(config.autocorr_peak_threshold),
        "amdf_conf_threshold": float(config.amdf_conf_threshold),
        "classification_margin": float(config.classification_margin),
        "uncertain_confidence_threshold": float(config.uncertain_confidence_threshold),
        "overall_clip_label": overall_label,
        "overall_clip_confidence": float(overall_confidence),
        "num_clip_windows": int(len(clip_windows)),
        "num_merged_segments": int(len(merged_segments)),

        "frequency_window_name": config.frequency_window_name,
        "spectrum_start_sec": float(config.spectrum_start_sec),
        "spectrum_length_ms": float(config.spectrum_length_ms),
        "selected_fragment_samples": int(selected_fragment_raw.size),
        "spectrum_bins": int(spectrum_frequencies_hz.size),
        "spectrum_peak_frequency_hz": peak_frequency_hz,
        "spectrum_peak_magnitude": peak_magnitude,
        "spectrum_peak_power_db": peak_power_db,

        "spectrogram_frame_ms": float(config.frame_ms),
        "spectrogram_hop_ms": float(config.hop_ms),
        "spectrogram_time_bins": int(spectrogram_times_sec.size),
        "spectrogram_frequency_bins": int(spectrogram_frequencies_hz.size),
        "spectrogram_peak_time_sec": spectrogram_peak_time_sec,
        "spectrogram_peak_frequency_hz": spectrogram_peak_frequency_hz,
        "spectrogram_peak_power_db": spectrogram_peak_power_db,

        "cepstrum_values_count": int(cepstrum_values.size),
        "cepstrum_quefrency_min_ms": float(1000.0 / config.f0_max_hz),
        "cepstrum_quefrency_max_ms": float(1000.0 / config.f0_min_hz),

        "mean_spectral_centroid_hz": safe_mean(spectral_centroid_hz),
        "median_spectral_centroid_hz": safe_median(spectral_centroid_hz),
        "min_spectral_centroid_hz": safe_min(spectral_centroid_hz),
        "max_spectral_centroid_hz": safe_max(spectral_centroid_hz),

        "mean_effective_bandwidth_hz": safe_mean(effective_bandwidth_hz),
        "median_effective_bandwidth_hz": safe_median(effective_bandwidth_hz),

        "mean_spectral_flatness": safe_mean(spectral_flatness),
        "median_spectral_flatness": safe_median(spectral_flatness),

        "mean_spectral_crest_factor": safe_mean(spectral_crest_factor),
        "median_spectral_crest_factor": safe_median(spectral_crest_factor),
    }

    for key, value in clip_features_global.items():
        summary[key] = float(value) if isinstance(value, (int, float, np.floating)) else value

    return AnalysisResult(
        config=config,
        audio=audio,
        signal_time=signal_time,
        frames=frames,
        frame_times=frame_times,
        volumes=volumes,
        stes=stes,
        zcrs=zcrs,
        silent_mask=silent_mask,
        f0_autocorr=f0_autocorr,
        f0_amdf=f0_amdf,
        autocorr_confidence=autocorr_confidence,
        amdf_confidence=amdf_confidence,
        voiced_mask=voiced_mask,
        spectrum_frequencies_hz=spectrum_frequencies_hz,
        spectrum_magnitude=spectrum_magnitude,
        spectrum_power=spectrum_power,
        spectrum_power_db=spectrum_power_db,
        selected_fragment_time=selected_fragment_time,
        selected_fragment_raw=selected_fragment_raw,
        selected_fragment_windowed=selected_fragment_windowed,
        selected_window_values=selected_window_values,
        spectral_centroid_hz=spectral_centroid_hz,
        effective_bandwidth_hz=effective_bandwidth_hz,
        spectral_flatness=spectral_flatness,
        spectral_crest_factor=spectral_crest_factor,
        spectrogram_times_sec=spectrogram_times_sec,
        spectrogram_frequencies_hz=spectrogram_frequencies_hz,
        spectrogram_power=spectrogram_power,
        spectrogram_power_db=spectrogram_power_db,
        cepstrum_quefrency_sec=cepstrum_quefrency_sec,
        cepstrum_values=cepstrum_values,
        f0_cepstrum=f0_cepstrum,
        cepstrum_confidence=cepstrum_confidence,
        cepstrum_peak_indices=cepstrum_peak_indices,
        clip_features_global=clip_features_global,
        clip_windows=clip_windows,
        merged_segments=merged_segments,
        assumptions=assumptions,
        summary=summary,
    )