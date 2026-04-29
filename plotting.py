from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from windows import get_window, apply_window


COLOR_SIGNAL = "#8f8f8f"

COLOR_SILENCE = "#e8a6a1"
COLOR_VOICED = "#9ad9b0"
COLOR_UNVOICED = "#efd18a"

COLOR_SPEECH = "#7fc97f"
COLOR_MUSIC = "#fdc086"
COLOR_UNCERTAIN = "#beaed4"

COLOR_F0_AUTOCORR = "#d95f5f"
COLOR_F0_AMDF = "#5dade2"
COLOR_F0_CEPSTRUM = "#59a14f"

COLOR_FFT_RAW = "#4c78a8"
COLOR_FFT_WINDOWED = "#d95f5f"
COLOR_WINDOW = "#666666"
COLOR_SPECTRUM = "#4c78a8"
COLOR_SPECTRUM_PEAK = "#d95f5f"

COLOR_CEPSTRUM = "#4c78a8"
COLOR_CEPSTRUM_RANGE = "#efd18a"
COLOR_CEPSTRUM_PEAK = "#d95f5f"

COLOR_SPECTRAL_CENTROID = "#4c78a8"
COLOR_EFFECTIVE_BANDWIDTH = "#59a14f"
COLOR_SPECTRAL_FLATNESS = "#f28e2b"
COLOR_SPECTRAL_CREST = "#b07aa1"

TIME_EPS = 1e-12
EPS = 1e-12

WINDOW_NAMES = [
    "rectangular",
    "triangular",
    "hamming",
    "hann",
    "blackman",
]


def mask_to_intervals(mask: np.ndarray, frame_times: np.ndarray, frame_duration_sec: float):
    intervals = []
    if mask.size == 0 or frame_times.size == 0:
        return intervals

    in_region = False
    start_time = 0.0

    for i, flag in enumerate(mask):
        if flag and not in_region:
            start_time = max(0.0, frame_times[i] - frame_duration_sec / 2.0)
            in_region = True

        is_last = i == len(mask) - 1
        if in_region and ((not flag) or is_last):
            end_idx = i if (flag and is_last) else i - 1
            end_time = frame_times[end_idx] + frame_duration_sec / 2.0
            intervals.append((start_time, end_time))
            in_region = False

    return intervals


def class_color(label: str) -> str:
    if label == "mowa":
        return COLOR_SPEECH
    if label == "muzyka":
        return COLOR_MUSIC
    return COLOR_UNCERTAIN


def shade_intervals(ax, intervals, color, alpha):
    for start, end in intervals:
        if end - start > TIME_EPS:
            ax.axvspan(start, end, color=color, alpha=alpha, linewidth=0)


def shade_segments(ax, segments):
    for segment in segments:
        ax.axvspan(
            segment["start_s"],
            segment["end_s"],
            color=class_color(segment["label"]),
            alpha=0.18,
            linewidth=0,
        )


def frame_class_masks(result):
    silent_mask = result.silent_mask.astype(bool)
    voiced_mask = result.voiced_mask.astype(bool) & (~silent_mask)
    unvoiced_mask = (~silent_mask) & (~voiced_mask)
    return voiced_mask, unvoiced_mask, silent_mask


def waveform_legend_handles():
    return [
        Line2D([0], [0], color=COLOR_SIGNAL, linewidth=1.2, label="Sygnał"),
        Patch(facecolor=COLOR_SILENCE, alpha=0.25, label="Cisza"),
        Patch(facecolor=COLOR_SPEECH, alpha=0.18, label="Mowa"),
        Patch(facecolor=COLOR_MUSIC, alpha=0.18, label="Muzyka"),
        Patch(facecolor=COLOR_UNCERTAIN, alpha=0.18, label="Niejednoznaczne"),
    ]


def voicing_legend_handles():
    return [
        Patch(facecolor=COLOR_VOICED, alpha=0.70, label="Dźwięczne (V)"),
        Patch(facecolor=COLOR_UNVOICED, alpha=0.70, label="Bezdźwięczne (U)"),
        Patch(facecolor=COLOR_SILENCE, alpha=0.70, label="Cisza (S)"),
    ]


def plot_empty_message(ax, title, message):
    ax.set_title(title)
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=ax.transAxes,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def plot_waveform_panel(ax, result):
    frame_duration_sec = result.config.frame_ms / 1000.0
    silent_intervals = mask_to_intervals(result.silent_mask, result.frame_times, frame_duration_sec)

    ax.plot(result.signal_time, result.audio.signal, linewidth=1.0, color=COLOR_SIGNAL)
    shade_intervals(ax, silent_intervals, COLOR_SILENCE, 0.25)
    shade_segments(ax, result.merged_segments)

    ax.set_title("Przebieg czasowy sygnału")
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Amplituda")
    ax.grid(True, alpha=0.3)
    ax.legend(handles=waveform_legend_handles(), loc="upper right")


def plot_volume_panel(ax, result):
    ax.plot(result.frame_times, result.volumes, linewidth=1.2, color="#4c78a8")
    ax.axhline(
        result.summary["silence_volume_threshold"],
        linestyle="--",
        linewidth=1.0,
        color="#666666",
        label="Próg ciszy",
    )
    ax.axhline(
        result.summary["voiced_volume_threshold"],
        linestyle=":",
        linewidth=1.0,
        color="#444444",
        label="Próg voiced",
    )
    ax.set_title("Volume")
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Wartość")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")


def plot_ste_panel(ax, result):
    ax.plot(result.frame_times, result.stes, linewidth=1.2, color="#4c78a8")
    ax.set_title("STE")
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Wartość")
    ax.grid(True, alpha=0.3)


def plot_zcr_panel(ax, result):
    ax.plot(result.frame_times, result.zcrs, linewidth=1.2, color="#4c78a8")
    ax.axhline(
        result.summary["silence_zcr_threshold"],
        linestyle="--",
        linewidth=1.0,
        color="#666666",
        label="Próg ciszy",
    )
    ax.axhline(
        result.summary["voiced_zcr_threshold"],
        linestyle=":",
        linewidth=1.0,
        color="#444444",
        label="Próg voiced",
    )
    ax.set_title("ZCR")
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Wartość")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")


def plot_voicing_class_panel(ax, result):
    frame_duration_sec = result.config.frame_ms / 1000.0
    voiced_mask, unvoiced_mask, silent_mask = frame_class_masks(result)

    voiced_intervals = mask_to_intervals(voiced_mask, result.frame_times, frame_duration_sec)
    unvoiced_intervals = mask_to_intervals(unvoiced_mask, result.frame_times, frame_duration_sec)
    silent_intervals = mask_to_intervals(silent_mask, result.frame_times, frame_duration_sec)

    shade_intervals(ax, voiced_intervals, COLOR_VOICED, 0.70)
    shade_intervals(ax, unvoiced_intervals, COLOR_UNVOICED, 0.70)
    shade_intervals(ax, silent_intervals, COLOR_SILENCE, 0.70)

    ax.plot(result.signal_time, result.audio.signal, color=COLOR_SIGNAL, linewidth=0.6, alpha=0.55)

    ax.set_title("Klasyfikacja: dźwięczne / bezdźwięczne / cisza")
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Amplituda")
    ax.grid(True, alpha=0.25)
    ax.legend(handles=voicing_legend_handles(), loc="upper right")


def plot_f0_comparison_panel(ax, result):
    valid_ac = np.isfinite(result.f0_autocorr)
    valid_amdf = np.isfinite(result.f0_amdf)

    f0_cepstrum = getattr(result, "f0_cepstrum", np.array([], dtype=float))
    valid_cepstrum = np.isfinite(f0_cepstrum)

    if np.any(valid_ac):
        ax.scatter(
            result.frame_times[valid_ac],
            result.f0_autocorr[valid_ac],
            s=14,
            color=COLOR_F0_AUTOCORR,
            alpha=0.85,
            label="Autokorelacja",
            edgecolors="none",
        )

    if np.any(valid_amdf):
        ax.scatter(
            result.frame_times[valid_amdf],
            result.f0_amdf[valid_amdf],
            s=14,
            color=COLOR_F0_AMDF,
            alpha=0.85,
            label="AMDF",
            edgecolors="none",
        )

    if f0_cepstrum.size == result.frame_times.size and np.any(valid_cepstrum):
        ax.scatter(
            result.frame_times[valid_cepstrum],
            f0_cepstrum[valid_cepstrum],
            s=14,
            color=COLOR_F0_CEPSTRUM,
            alpha=0.85,
            label="Cepstrum",
            edgecolors="none",
        )

    finite_vals = []

    if np.any(valid_ac):
        finite_vals.append(np.nanmax(result.f0_autocorr[valid_ac]))

    if np.any(valid_amdf):
        finite_vals.append(np.nanmax(result.f0_amdf[valid_amdf]))

    if f0_cepstrum.size == result.frame_times.size and np.any(valid_cepstrum):
        finite_vals.append(np.nanmax(f0_cepstrum[valid_cepstrum]))

    if finite_vals:
        y_max = max(float(np.max(finite_vals)) * 1.05, result.config.f0_max_hz * 1.05)
    else:
        y_max = result.config.f0_max_hz * 1.05

    ax.set_title("Częstotliwość tonu podstawowego (F0): autokorelacja / AMDF / cepstrum")
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("F0 [Hz]")
    ax.set_ylim(0, y_max)
    ax.grid(True, alpha=0.3)

    if np.any(valid_ac) or np.any(valid_amdf) or np.any(valid_cepstrum):
        ax.legend(loc="upper center", ncol=3)


def plot_selected_fragment_panel(ax, result):
    selected_time = np.asarray(result.selected_fragment_time, dtype=float)
    selected_raw = np.asarray(result.selected_fragment_raw, dtype=float)
    selected_windowed = np.asarray(result.selected_fragment_windowed, dtype=float)
    selected_window_values = np.asarray(result.selected_window_values, dtype=float)

    if selected_time.size == 0 or selected_raw.size == 0:
        plot_empty_message(
            ax,
            "Wybrany fragment sygnału po zastosowaniu okna",
            "Brak wybranego fragmentu sygnału.",
        )
        return

    selected_raw_centered = selected_raw - np.mean(selected_raw)

    ax.plot(
        selected_time,
        selected_raw_centered,
        linewidth=1.0,
        color=COLOR_FFT_RAW,
        label="Fragment po odjęciu średniej",
    )

    if selected_windowed.size == selected_time.size:
        ax.plot(
            selected_time,
            selected_windowed,
            linewidth=1.1,
            color=COLOR_FFT_WINDOWED,
            label="Fragment po oknie",
        )

    ax.set_title(
        "Wybrany fragment sygnału po zastosowaniu okna "
        + str(result.config.frequency_window_name)
    )
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Amplituda")
    ax.grid(True, alpha=0.3)

    lines, labels = ax.get_legend_handles_labels()

    if selected_window_values.size == selected_time.size:
        ax_window = ax.twinx()
        ax_window.plot(
            selected_time,
            selected_window_values,
            linewidth=1.0,
            linestyle="--",
            color=COLOR_WINDOW,
            alpha=0.85,
            label="Wartości okna",
        )
        ax_window.set_ylabel("Wartość okna")

        window_lines, window_labels = ax_window.get_legend_handles_labels()
        lines += window_lines
        labels += window_labels

    ax.legend(lines, labels, loc="upper right")


def plot_fft_spectrum_panel(ax, result):
    frequencies_hz = np.asarray(result.spectrum_frequencies_hz, dtype=float)
    power_db = np.asarray(result.spectrum_power_db, dtype=float)

    if frequencies_hz.size == 0 or power_db.size == 0:
        plot_empty_message(
            ax,
            "Widmo częstotliwościowe FFT",
            "Brak danych widma FFT.",
        )
        return

    ax.plot(
        frequencies_hz,
        power_db,
        linewidth=1.0,
        color=COLOR_SPECTRUM,
        label="Moc widma [dB]",
    )

    peak_frequency_hz = result.summary.get("spectrum_peak_frequency_hz")
    peak_power_db = result.summary.get("spectrum_peak_power_db")

    if peak_frequency_hz is not None and peak_power_db is not None:
        ax.scatter(
            [peak_frequency_hz],
            [peak_power_db],
            s=45,
            color=COLOR_SPECTRUM_PEAK,
            zorder=5,
            label="Najsilniejsza składowa",
        )
        ax.axvline(
            peak_frequency_hz,
            linestyle="--",
            linewidth=0.9,
            color=COLOR_SPECTRUM_PEAK,
            alpha=0.75,
        )

    ax.set_title("Widmo częstotliwościowe FFT")
    ax.set_xlabel("Częstotliwość [Hz]")
    ax.set_ylabel("Moc [dB]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")


def plot_cepstrum_panel(ax, result):
    quefrency_sec = np.asarray(getattr(result, "cepstrum_quefrency_sec", np.array([], dtype=float)), dtype=float)
    cepstrum_values = np.asarray(getattr(result, "cepstrum_values", np.array([], dtype=float)), dtype=float)

    if quefrency_sec.size == 0 or cepstrum_values.size == 0:
        plot_empty_message(
            ax,
            "Cepstrum wybranego fragmentu",
            "Brak danych cepstrum.",
        )
        return

    quefrency_ms = quefrency_sec * 1000.0

    min_quefrency_ms = 1000.0 / float(result.config.f0_max_hz)
    max_quefrency_ms = 1000.0 / float(result.config.f0_min_hz)

    display_min_ms = max(1.0, 0.5 * min_quefrency_ms)
    display_max_ms = min(max_quefrency_ms * 1.25, 40.0)

    display_mask = (
        (quefrency_ms >= display_min_ms)
        & (quefrency_ms <= display_max_ms)
    )

    f0_mask = (
        (quefrency_ms >= min_quefrency_ms)
        & (quefrency_ms <= max_quefrency_ms)
    )

    ax.plot(
        quefrency_ms,
        cepstrum_values,
        linewidth=1.0,
        color=COLOR_CEPSTRUM,
        label="Cepstrum rzeczywiste",
    )

    ax.axvspan(
        min_quefrency_ms,
        max_quefrency_ms,
        color=COLOR_CEPSTRUM_RANGE,
        alpha=0.30,
        linewidth=0,
        label="Zakres szukania F0",
    )

    if np.any(f0_mask):
        local_values = cepstrum_values[f0_mask]
        local_quefrency_ms = quefrency_ms[f0_mask]

        if local_values.size > 0:
            peak_local_index = int(np.argmax(local_values))
            peak_quefrency_ms = float(local_quefrency_ms[peak_local_index])
            peak_value = float(local_values[peak_local_index])

            if peak_quefrency_ms > 0.0:
                estimated_f0 = 1000.0 / peak_quefrency_ms
                label = f"Pik cepstrum: {estimated_f0:.2f} Hz"
            else:
                label = "Pik cepstrum"

            ax.scatter(
                [peak_quefrency_ms],
                [peak_value],
                s=45,
                color=COLOR_CEPSTRUM_PEAK,
                zorder=5,
                label=label,
            )
            ax.axvline(
                peak_quefrency_ms,
                linestyle="--",
                linewidth=0.9,
                color=COLOR_CEPSTRUM_PEAK,
                alpha=0.75,
            )

    ax.set_xlim(display_min_ms, display_max_ms)

    if np.any(display_mask):
        visible_values = cepstrum_values[display_mask]
        if visible_values.size > 0:
            y_min = float(np.min(visible_values))
            y_max = float(np.max(visible_values))

            if np.isfinite(y_min) and np.isfinite(y_max) and y_max > y_min:
                margin = 0.10 * (y_max - y_min)
                ax.set_ylim(y_min - margin, y_max + margin)

    ax.set_title(
        "Cepstrum wybranego fragmentu "
        f"(widok od {display_min_ms:.2f} ms do {display_max_ms:.2f} ms)"
    )
    ax.set_xlabel("Quefrency [ms]")
    ax.set_ylabel("Wartość cepstrum")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")


def plot_spectrogram_panel(ax, result, fig=None):
    times_sec = np.asarray(getattr(result, "spectrogram_times_sec", np.array([], dtype=float)), dtype=float)
    frequencies_hz = np.asarray(getattr(result, "spectrogram_frequencies_hz", np.array([], dtype=float)), dtype=float)
    power_db = np.asarray(getattr(result, "spectrogram_power_db", np.zeros((0, 0), dtype=float)), dtype=float)

    if times_sec.size == 0 or frequencies_hz.size == 0 or power_db.size == 0:
        plot_empty_message(
            ax,
            "Spektrogram",
            "Brak danych spektrogramu.",
        )
        return None

    mesh = ax.pcolormesh(
        times_sec,
        frequencies_hz,
        power_db.T,
        shading="auto",
    )

    ax.set_title(
        "Spektrogram "
        + str(result.config.frequency_window_name)
        + f" | ramka {result.config.frame_ms:.1f} ms | hop {result.config.hop_ms:.1f} ms"
    )
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Częstotliwość [Hz]")

    max_display_frequency = min(float(result.audio.sample_rate) / 2.0, 8000.0)
    ax.set_ylim(0.0, max_display_frequency)

    if fig is not None:
        colorbar = fig.colorbar(mesh, ax=ax, pad=0.01)
        colorbar.set_label("Moc [dB]")

    return mesh


def plot_spectral_centroid_panel(ax, result):
    values = np.asarray(result.spectral_centroid_hz, dtype=float)

    if result.frame_times.size == 0 or values.size == 0:
        plot_empty_message(
            ax,
            "Spectral Centroid",
            "Brak danych Spectral Centroid.",
        )
        return

    ax.plot(
        result.frame_times,
        values,
        linewidth=1.2,
        color=COLOR_SPECTRAL_CENTROID,
    )

    mean_value = result.summary.get("mean_spectral_centroid_hz")
    if mean_value is not None:
        ax.axhline(
            mean_value,
            linestyle="--",
            linewidth=0.9,
            color="#666666",
            label="Średnia",
        )
        ax.legend(loc="upper right")

    ax.set_title("Spectral Centroid / Frequency Centroid")
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Częstotliwość [Hz]")
    ax.grid(True, alpha=0.3)


def plot_effective_bandwidth_panel(ax, result):
    values = np.asarray(result.effective_bandwidth_hz, dtype=float)

    if result.frame_times.size == 0 or values.size == 0:
        plot_empty_message(
            ax,
            "Effective Bandwidth",
            "Brak danych Effective Bandwidth.",
        )
        return

    ax.plot(
        result.frame_times,
        values,
        linewidth=1.2,
        color=COLOR_EFFECTIVE_BANDWIDTH,
    )

    mean_value = result.summary.get("mean_effective_bandwidth_hz")
    if mean_value is not None:
        ax.axhline(
            mean_value,
            linestyle="--",
            linewidth=0.9,
            color="#666666",
            label="Średnia",
        )
        ax.legend(loc="upper right")

    ax.set_title("Effective Bandwidth")
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Pasmo [Hz]")
    ax.grid(True, alpha=0.3)


def plot_spectral_flatness_panel(ax, result):
    values = np.asarray(result.spectral_flatness, dtype=float)

    if result.frame_times.size == 0 or values.size == 0:
        plot_empty_message(
            ax,
            "Spectral Flatness Measure",
            "Brak danych Spectral Flatness.",
        )
        return

    ax.plot(
        result.frame_times,
        values,
        linewidth=1.2,
        color=COLOR_SPECTRAL_FLATNESS,
    )

    mean_value = result.summary.get("mean_spectral_flatness")
    if mean_value is not None:
        ax.axhline(
            mean_value,
            linestyle="--",
            linewidth=0.9,
            color="#666666",
            label="Średnia",
        )
        ax.legend(loc="upper right")

    ax.set_title("Spectral Flatness Measure")
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Wartość")
    ax.grid(True, alpha=0.3)


def plot_spectral_crest_factor_panel(ax, result):
    values = np.asarray(result.spectral_crest_factor, dtype=float)

    if result.frame_times.size == 0 or values.size == 0:
        plot_empty_message(
            ax,
            "Spectral Crest Factor",
            "Brak danych Spectral Crest Factor.",
        )
        return

    ax.plot(
        result.frame_times,
        values,
        linewidth=1.2,
        color=COLOR_SPECTRAL_CREST,
    )

    mean_value = result.summary.get("mean_spectral_crest_factor")
    if mean_value is not None:
        ax.axhline(
            mean_value,
            linestyle="--",
            linewidth=0.9,
            color="#666666",
            label="Średnia",
        )
        ax.legend(loc="upper right")

    ax.set_title("Spectral Crest Factor")
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Wartość")
    ax.grid(True, alpha=0.3)


def compute_windowed_fragment_spectrum(fragment, sample_rate, window_name):
    fragment = np.asarray(fragment, dtype=float)

    if fragment.size == 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty

    centered = fragment - np.mean(fragment)
    windowed = apply_window(centered, window_name)

    frequencies_hz = np.fft.rfftfreq(fragment.size, d=1.0 / sample_rate)
    fft_values = np.fft.rfft(windowed)
    magnitude = np.abs(fft_values)
    power_db = 20.0 * np.log10(magnitude + EPS)

    return frequencies_hz, windowed, power_db


def compute_window_function_spectrum(window_values, sample_rate):
    window_values = np.asarray(window_values, dtype=float)

    if window_values.size == 0:
        empty = np.array([], dtype=float)
        return empty, empty

    frequencies_hz = np.fft.rfftfreq(window_values.size, d=1.0 / sample_rate)
    fft_values = np.fft.rfft(window_values)
    magnitude = np.abs(fft_values)

    if np.max(magnitude) > EPS:
        normalized_magnitude = magnitude / np.max(magnitude)
    else:
        normalized_magnitude = magnitude

    magnitude_db = 20.0 * np.log10(normalized_magnitude + EPS)

    return frequencies_hz, magnitude_db


def plot_window_comparison_panel(axes, result):
    selected_raw = np.asarray(result.selected_fragment_raw, dtype=float)

    if selected_raw.size == 0:
        for ax in axes:
            plot_empty_message(
                ax,
                "Porównanie funkcji okienkowych",
                "Brak wybranego fragmentu sygnału.",
            )
        return

    n = selected_raw.size
    sample_rate = result.audio.sample_rate
    sample_indices = np.arange(n)
    centered = selected_raw - np.mean(selected_raw)

    ax_windows_time = axes[0]
    ax_windows_spectrum = axes[1]
    ax_fragment_time = axes[2]
    ax_fragment_spectrum = axes[3]

    for window_name in WINDOW_NAMES:
        window_values = get_window(window_name, n)

        ax_windows_time.plot(
            sample_indices,
            window_values,
            linewidth=1.0,
            label=window_name,
        )

        window_freqs, window_db = compute_window_function_spectrum(window_values, sample_rate)

        ax_windows_spectrum.plot(
            window_freqs,
            window_db,
            linewidth=1.0,
            label=window_name,
        )

        frequencies_hz, windowed_fragment, fragment_power_db = compute_windowed_fragment_spectrum(
            selected_raw,
            sample_rate,
            window_name,
        )

        ax_fragment_time.plot(
            sample_indices,
            windowed_fragment,
            linewidth=0.9,
            label=window_name,
        )

        ax_fragment_spectrum.plot(
            frequencies_hz,
            fragment_power_db,
            linewidth=0.9,
            label=window_name,
        )

    ax_windows_time.set_title("Porównanie okien — dziedzina czasu")
    ax_windows_time.set_xlabel("Próbka")
    ax_windows_time.set_ylabel("Wartość okna")
    ax_windows_time.grid(True, alpha=0.3)
    ax_windows_time.legend(loc="upper right", ncol=3)

    ax_windows_spectrum.set_title("Porównanie okien — widmo funkcji okna [dB]")
    ax_windows_spectrum.set_xlabel("Częstotliwość [Hz]")
    ax_windows_spectrum.set_ylabel("Poziom względny [dB]")
    ax_windows_spectrum.set_ylim(-140, 5)
    ax_windows_spectrum.grid(True, alpha=0.3)
    ax_windows_spectrum.legend(loc="upper right", ncol=3)

    ax_fragment_time.plot(
        sample_indices,
        centered,
        linewidth=0.8,
        color="#222222",
        alpha=0.35,
        label="oryginał po odjęciu średniej",
    )

    ax_fragment_time.set_title("Ten sam fragment po zastosowaniu różnych okien")
    ax_fragment_time.set_xlabel("Próbka")
    ax_fragment_time.set_ylabel("Amplituda")
    ax_fragment_time.grid(True, alpha=0.3)
    ax_fragment_time.legend(loc="upper right", ncol=3)

    ax_fragment_spectrum.set_title("Widmo tego samego fragmentu po różnych oknach [dB]")
    ax_fragment_spectrum.set_xlabel("Częstotliwość [Hz]")
    ax_fragment_spectrum.set_ylabel("Poziom [dB]")
    ax_fragment_spectrum.grid(True, alpha=0.3)
    ax_fragment_spectrum.legend(loc="upper right", ncol=3)


def populate_dashboard_figure(fig: Figure, result):
    fig.clear()
    axes = fig.subplots(14, 1, sharex=False)

    plot_waveform_panel(axes[0], result)
    plot_volume_panel(axes[1], result)
    plot_ste_panel(axes[2], result)
    plot_zcr_panel(axes[3], result)
    plot_voicing_class_panel(axes[4], result)
    plot_f0_comparison_panel(axes[5], result)

    plot_selected_fragment_panel(axes[6], result)
    plot_fft_spectrum_panel(axes[7], result)
    plot_cepstrum_panel(axes[8], result)
    plot_spectrogram_panel(axes[9], result, fig=fig)

    plot_spectral_centroid_panel(axes[10], result)
    plot_effective_bandwidth_panel(axes[11], result)
    plot_spectral_flatness_panel(axes[12], result)
    plot_spectral_crest_factor_panel(axes[13], result)

    fig.tight_layout(pad=2.0)
    return fig


def build_dashboard_figure(result, figsize=(13.5, 42), dpi=100):
    fig = Figure(figsize=figsize, dpi=dpi)
    populate_dashboard_figure(fig, result)
    return fig


def build_waveform_figure(result, figsize=(12, 4), dpi=120):
    fig = Figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111)
    plot_waveform_panel(ax, result)
    fig.tight_layout()
    return fig


def build_frame_features_figure(result, figsize=(12, 7), dpi=120):
    fig = Figure(figsize=figsize, dpi=dpi)
    axes = fig.subplots(3, 1, sharex=True)
    plot_volume_panel(axes[0], result)
    plot_ste_panel(axes[1], result)
    plot_zcr_panel(axes[2], result)
    fig.tight_layout()
    return fig


def build_pitch_figure(result, figsize=(12, 7), dpi=120):
    fig = Figure(figsize=figsize, dpi=dpi)
    axes = fig.subplots(2, 1, sharex=True)
    plot_voicing_class_panel(axes[0], result)
    plot_f0_comparison_panel(axes[1], result)
    fig.tight_layout()
    return fig


def build_spectrum_figure(result, figsize=(12, 7), dpi=120):
    fig = Figure(figsize=figsize, dpi=dpi)
    axes = fig.subplots(2, 1, sharex=False)
    plot_selected_fragment_panel(axes[0], result)
    plot_fft_spectrum_panel(axes[1], result)
    fig.tight_layout()
    return fig


def build_cepstrum_figure(result, figsize=(12, 5), dpi=120):
    fig = Figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111)
    plot_cepstrum_panel(ax, result)
    fig.tight_layout()
    return fig


def build_spectrogram_figure(result, figsize=(12, 6), dpi=120):
    fig = Figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111)
    plot_spectrogram_panel(ax, result, fig=fig)
    fig.tight_layout()
    return fig


def build_frequency_features_figure(result, figsize=(12, 10), dpi=120):
    fig = Figure(figsize=figsize, dpi=dpi)
    axes = fig.subplots(4, 1, sharex=True)

    plot_spectral_centroid_panel(axes[0], result)
    plot_effective_bandwidth_panel(axes[1], result)
    plot_spectral_flatness_panel(axes[2], result)
    plot_spectral_crest_factor_panel(axes[3], result)

    fig.tight_layout()
    return fig


def build_window_comparison_figure(result, figsize=(13, 12), dpi=120):
    fig = Figure(figsize=figsize, dpi=dpi)
    axes = fig.subplots(4, 1, sharex=False)

    plot_window_comparison_panel(axes, result)

    fig.tight_layout(pad=2.0)
    return fig
