from dataclasses import dataclass, field
from typing import Dict, Any, List
import numpy as np


@dataclass
class AnalysisConfig:
    frame_ms: float = 20.0
    hop_ms: float = 10.0

    silence_volume_threshold: float = 0.02
    silence_zcr_threshold: float = 0.08

    f0_min_hz: float = 70.0
    f0_max_hz: float = 350.0

    autocorr_peak_threshold: float = 0.30
    amdf_conf_threshold: float = 0.55

    voiced_zcr_threshold: float = 0.20
    voiced_volume_ratio_to_max: float = 0.10

    clip_ms: float = 2000.0
    clip_hop_ms: float = 1000.0
    entropy_subframes: int = 10

    frequency_window_name: str = "hann"
    spectrum_start_sec: float = 0.0
    spectrum_length_ms: float = 40.0

    # Progi heurystycznej klasyfikacji mowa/muzyka
    speech_lster_threshold: float = 0.30
    music_lster_threshold: float = 0.18

    speech_pause_ratio_threshold: float = 0.12
    music_pause_ratio_threshold: float = 0.06

    speech_hzcrr_threshold: float = 0.18
    music_hzcrr_threshold: float = 0.10

    speech_zstd_threshold: float = 0.045
    music_zstd_threshold: float = 0.025

    speech_vstd_threshold: float = 0.18
    music_vstd_threshold: float = 0.10

    speech_vu_threshold: float = 0.12
    music_vu_threshold: float = 0.06

    music_voiced_ratio_threshold: float = 0.85
    speech_voiced_ratio_threshold: float = 0.70
    music_pause_for_voiced_threshold: float = 0.05
    speech_pause_for_voiced_threshold: float = 0.10

    speech_energy_entropy_threshold: float = 2.70
    music_energy_entropy_threshold: float = 2.10

    classification_margin: float = 1.0
    uncertain_confidence_threshold: float = 0.12


@dataclass
class AudioData:
    file_path: str
    signal: np.ndarray
    sample_rate: int
    duration_sec: float
    num_channels: int
    sample_width_bytes: int


@dataclass
class ClipWindowResult:
    clip_index: int
    start_s: float
    end_s: float
    label: str
    confidence: float
    speech_score: float
    music_score: float
    reasons: List[str] = field(default_factory=list)
    features: Dict[str, float] = field(default_factory=dict)


@dataclass
class AnalysisResult:
    config: AnalysisConfig
    audio: AudioData

    signal_time: np.ndarray
    frames: np.ndarray
    frame_times: np.ndarray

    volumes: np.ndarray
    stes: np.ndarray
    zcrs: np.ndarray

    silent_mask: np.ndarray

    f0_autocorr: np.ndarray
    f0_amdf: np.ndarray
    autocorr_confidence: np.ndarray
    amdf_confidence: np.ndarray
    voiced_mask: np.ndarray

    spectrum_frequencies_hz: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    spectrum_magnitude: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    spectrum_power: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    spectrum_power_db: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))

    selected_fragment_time: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    selected_fragment_raw: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    selected_fragment_windowed: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    selected_window_values: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))

    spectral_centroid_hz: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    effective_bandwidth_hz: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    spectral_flatness: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    spectral_crest_factor: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))

    spectrogram_times_sec: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    spectrogram_frequencies_hz: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    spectrogram_power: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    spectrogram_power_db: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))

    cepstrum_quefrency_sec: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    cepstrum_values: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))

    f0_cepstrum: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    cepstrum_confidence: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    cepstrum_peak_indices: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int32))

    clip_features_global: Dict[str, Any] = field(default_factory=dict)
    clip_windows: List[ClipWindowResult] = field(default_factory=list)
    merged_segments: List[Dict[str, Any]] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)