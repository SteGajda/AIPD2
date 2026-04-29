from typing import Dict, List, Tuple

from models import AnalysisConfig


LABEL_SPEECH = "mowa"
LABEL_MUSIC = "muzyka"
LABEL_UNCERTAIN = "niejednoznaczne"
EPS = 1e-12
TIME_EPS = 1e-9


def resolve_config(config: AnalysisConfig | None) -> AnalysisConfig:
    return config if config is not None else AnalysisConfig()


def confidence_from_scores(speech_score: float, music_score: float) -> float:
    total = max(EPS, speech_score + music_score)
    return abs(speech_score - music_score) / total


def label_from_scores(speech_score: float, music_score: float, config: AnalysisConfig) -> Tuple[str, float]:
    confidence = confidence_from_scores(speech_score, music_score)
    diff = speech_score - music_score

    if abs(diff) < config.classification_margin or confidence < config.uncertain_confidence_threshold:
        return LABEL_UNCERTAIN, confidence

    if diff > 0.0:
        return LABEL_SPEECH, confidence
    if diff < 0.0:
        return LABEL_MUSIC, confidence
    return LABEL_UNCERTAIN, confidence


def classify_speech_music(
    features: Dict[str, float],
    config: AnalysisConfig | None = None,
) -> Tuple[str, float, float, float, List[str]]:
    config = resolve_config(config)

    speech_score = 0.0
    music_score = 0.0
    reasons: List[str] = []

    lster = float(features.get("LSTER", 0.0))
    hzcrr = float(features.get("HZCRR", 0.0))
    zstd = float(features.get("ZSTD", 0.0))
    vstd = float(features.get("VSTD", 0.0))
    vu = float(features.get("VU", 0.0))
    pause_ratio = float(features.get("PauseRatio", 0.0))
    voiced_ratio = float(features.get("VoicedRatio", 0.0))
    energy_entropy = float(features.get("EnergyEntropy", 0.0))

    if lster >= config.speech_lster_threshold:
        speech_score += 2.0
        reasons.append("wysoki LSTER -> więcej ramek o niskiej energii, typowe dla mowy")
    elif lster <= config.music_lster_threshold:
        music_score += 2.0
        reasons.append("niski LSTER -> bardziej ciągła energia, typowe dla muzyki")

    if pause_ratio >= config.speech_pause_ratio_threshold:
        speech_score += 2.0
        reasons.append("duży udział pauz/ciszy -> wskazanie na mowę")
    elif pause_ratio <= config.music_pause_ratio_threshold:
        music_score += 2.0
        reasons.append("mały udział pauz/ciszy -> wskazanie na muzykę")

    if hzcrr >= config.speech_hzcrr_threshold:
        speech_score += 1.5
        reasons.append("wysoki HZCRR -> częste odcinki z podwyższonym ZCR")
    elif hzcrr <= config.music_hzcrr_threshold:
        music_score += 1.0
        reasons.append("niski HZCRR -> stabilniejszy ZCR, częściej muzyka")

    if zstd >= config.speech_zstd_threshold:
        speech_score += 1.5
        reasons.append("duże ZSTD -> większa zmienność ZCR, częściej mowa")
    elif zstd <= config.music_zstd_threshold:
        music_score += 1.0
        reasons.append("małe ZSTD -> bardziej stabilny ZCR, częściej muzyka")

    if vstd >= config.speech_vstd_threshold:
        speech_score += 1.0
        reasons.append("duże VSTD -> większa zmienność głośności")
    elif vstd <= config.music_vstd_threshold:
        music_score += 1.0
        reasons.append("małe VSTD -> bardziej wyrównana głośność")

    if vu >= config.speech_vu_threshold:
        speech_score += 0.5
        reasons.append("duże VU -> bardziej pofalowany kontur głośności")
    elif vu <= config.music_vu_threshold:
        music_score += 0.5
        reasons.append("małe VU -> łagodniejsze zmiany konturu głośności")

    if voiced_ratio >= config.music_voiced_ratio_threshold and pause_ratio <= config.music_pause_for_voiced_threshold:
        music_score += 1.0
        reasons.append("bardzo wysoki udział fragmentów dźwięcznych i mało ciszy -> muzyka")
    elif voiced_ratio <= config.speech_voiced_ratio_threshold and pause_ratio >= config.speech_pause_for_voiced_threshold:
        speech_score += 0.5
        reasons.append("mniejszy udział fragmentów dźwięcznych i więcej pauz -> mowa")

    if energy_entropy >= config.speech_energy_entropy_threshold:
        speech_score += 0.5
        reasons.append("wyższa entropia energii -> mniej jednorodna energia, częściej mowa")
    elif energy_entropy <= config.music_energy_entropy_threshold:
        music_score += 0.5
        reasons.append("niższa entropia energii -> bardziej uporządkowana energia, częściej muzyka")

    label, confidence = label_from_scores(speech_score, music_score, config)
    if label == LABEL_UNCERTAIN:
        reasons.append("niewielka przewaga jednej klasy lub zbyt niska pewność -> wynik niejednoznaczny")

    return label, confidence, speech_score, music_score, reasons


def _sorted_windows(windows):
    return sorted(windows, key=lambda w: (w.start_s, w.end_s, w.label))


def _atomic_segments_from_windows(windows, config: AnalysisConfig | None = None):
    config = resolve_config(config)
    windows = _sorted_windows(windows)
    if not windows:
        return []

    boundaries = []
    for window in windows:
        boundaries.append(round(float(window.start_s), 9))
        boundaries.append(round(float(window.end_s), 9))

    boundaries = sorted(set(boundaries))
    if len(boundaries) < 2:
        return []

    atomic_segments = []

    for i in range(len(boundaries) - 1):
        start_s = float(boundaries[i])
        end_s = float(boundaries[i + 1])
        if end_s - start_s <= TIME_EPS:
            continue

        center_s = 0.5 * (start_s + end_s)
        covering = [
            window
            for window in windows
            if (window.start_s - TIME_EPS) <= center_s <= (window.end_s + TIME_EPS)
        ]

        if not covering:
            continue

        speech_score = sum(float(window.speech_score) for window in covering) / len(covering)
        music_score = sum(float(window.music_score) for window in covering) / len(covering)
        label, confidence = label_from_scores(speech_score, music_score, config)

        atomic_segments.append({
            "start_s": start_s,
            "end_s": end_s,
            "label": label,
            "confidence": float(confidence),
        })

    return atomic_segments


def merge_labeled_segments(windows, config: AnalysisConfig | None = None):
    atomic_segments = _atomic_segments_from_windows(windows, config)
    if not atomic_segments:
        return []

    merged = []
    current = atomic_segments[0].copy()
    confidence_weighted_sum = current["confidence"] * (current["end_s"] - current["start_s"])
    duration_sum = current["end_s"] - current["start_s"]

    for segment in atomic_segments[1:]:
        same_label = segment["label"] == current["label"]
        overlapping_or_touching = segment["start_s"] <= current["end_s"] + TIME_EPS

        if same_label and overlapping_or_touching:
            current["end_s"] = max(current["end_s"], segment["end_s"])
            seg_duration = segment["end_s"] - segment["start_s"]
            confidence_weighted_sum += segment["confidence"] * seg_duration
            duration_sum += seg_duration
        else:
            current["confidence"] = float(confidence_weighted_sum / max(EPS, duration_sum))
            merged.append(current.copy())
            current = segment.copy()
            duration_sum = current["end_s"] - current["start_s"]
            confidence_weighted_sum = current["confidence"] * duration_sum

    current["confidence"] = float(confidence_weighted_sum / max(EPS, duration_sum))
    merged.append(current.copy())
    return merged


def overall_label_from_windows(windows, config: AnalysisConfig | None = None):
    segments = merge_labeled_segments(windows, config)
    if not segments:
        return LABEL_UNCERTAIN, 0.0

    durations = {
        LABEL_SPEECH: 0.0,
        LABEL_MUSIC: 0.0,
        LABEL_UNCERTAIN: 0.0,
    }
    confidence_sum = 0.0
    total_duration = 0.0

    for segment in segments:
        duration = max(0.0, float(segment["end_s"] - segment["start_s"]))
        durations[segment["label"]] = durations.get(segment["label"], 0.0) + duration
        confidence_sum += duration * float(segment["confidence"])
        total_duration += duration

    best_label = max(durations.items(), key=lambda item: item[1])[0]
    mean_confidence = confidence_sum / total_duration if total_duration > 0.0 else 0.0
    return best_label, float(mean_confidence)