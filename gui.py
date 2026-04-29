import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from analyzer import analyze_audio_file
from exporters import export_analysis_bundle
from models import AnalysisConfig, AnalysisResult
from plotting import (
    plot_waveform_panel,
    plot_volume_panel,
    plot_ste_panel,
    plot_zcr_panel,
    plot_voicing_class_panel,
    plot_f0_comparison_panel,
    plot_selected_fragment_panel,
    plot_fft_spectrum_panel,
    plot_cepstrum_panel,
    plot_spectrogram_panel,
    plot_spectral_centroid_panel,
    plot_effective_bandwidth_panel,
    plot_spectral_flatness_panel,
    plot_spectral_crest_factor_panel,
)


FFT_WINDOW_NAMES = [
    "rectangular",
    "triangular",
    "hamming",
    "hann",
    "blackman",
]


class AudioAnalyzerGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("AiPD - Projekt 2 - Analiza częstotliwościowa")
        self.root.geometry("1480x980")

        self.config = AnalysisConfig()
        self.current_file_path = None
        self.current_result: AnalysisResult | None = None
        self.active_scroll_canvas = None

        self.window_var = tk.StringVar(value=self.config.frequency_window_name)
        self.frame_ms_var = tk.StringVar(value=str(self.config.frame_ms))
        self.hop_ms_var = tk.StringVar(value=str(self.config.hop_ms))
        self.spectrum_start_var = tk.StringVar(value=str(self.config.spectrum_start_sec))
        self.spectrum_length_var = tk.StringVar(value=str(self.config.spectrum_length_ms))

        self.build_ui()

    def build_ui(self):
        top_frame = ttk.Frame(self.root, padding=10)
        top_frame.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(
            top_frame,
            text="Wczytaj plik WAV",
            command=self.load_file,
        ).pack(side=tk.LEFT)

        ttk.Button(
            top_frame,
            text="Eksport CSV / wykresy",
            command=self.export_current_result,
        ).pack(side=tk.LEFT, padx=(8, 0))

        ttk.Button(
            top_frame,
            text="Przelicz analizę",
            command=self.recalculate_analysis,
        ).pack(side=tk.LEFT, padx=(8, 0))

        self.file_label = ttk.Label(top_frame, text="Brak wczytanego pliku", anchor="w")
        self.file_label.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(12, 0))

        self.params_label = ttk.Label(top_frame, text="")
        self.params_label.pack(side=tk.RIGHT)

        controls_frame = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        controls_frame.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(controls_frame, text="Okno FFT / spektrogram / cepstrum:").pack(side=tk.LEFT)

        self.window_combo = ttk.Combobox(
            controls_frame,
            textvariable=self.window_var,
            values=FFT_WINDOW_NAMES,
            state="readonly",
            width=14,
        )
        self.window_combo.pack(side=tk.LEFT, padx=(5, 12))

        ttk.Label(controls_frame, text="Ramka [ms]:").pack(side=tk.LEFT)

        self.frame_ms_entry = ttk.Entry(
            controls_frame,
            textvariable=self.frame_ms_var,
            width=8,
        )
        self.frame_ms_entry.pack(side=tk.LEFT, padx=(5, 12))

        ttk.Label(controls_frame, text="Hop [ms]:").pack(side=tk.LEFT)

        self.hop_ms_entry = ttk.Entry(
            controls_frame,
            textvariable=self.hop_ms_var,
            width=8,
        )
        self.hop_ms_entry.pack(side=tk.LEFT, padx=(5, 12))

        ttk.Label(controls_frame, text="Początek fragmentu [s]:").pack(side=tk.LEFT)

        self.spectrum_start_entry = ttk.Entry(
            controls_frame,
            textvariable=self.spectrum_start_var,
            width=10,
        )
        self.spectrum_start_entry.pack(side=tk.LEFT, padx=(5, 12))

        ttk.Label(controls_frame, text="Długość fragmentu [ms]:").pack(side=tk.LEFT)

        self.spectrum_length_entry = ttk.Entry(
            controls_frame,
            textvariable=self.spectrum_length_var,
            width=10,
        )
        self.spectrum_length_entry.pack(side=tk.LEFT, padx=(5, 12))

        ttk.Label(
            controls_frame,
            text="Zmiana parametrów wymaga kliknięcia: Przelicz analizę",
            foreground="#555555",
        ).pack(side=tk.LEFT, padx=(8, 0))

        self.update_params_label()

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        self.time_tab = ttk.Frame(self.notebook)
        self.frequency_tab = ttk.Frame(self.notebook)
        self.summary_tab = ttk.Frame(self.notebook)

        self.notebook.add(self.time_tab, text="Projekt 1 — czas")
        self.notebook.add(self.frequency_tab, text="Projekt 2 — częstotliwość")
        self.notebook.add(self.summary_tab, text="Podsumowanie / metryki")

        self.time_content = self.create_scrollable_area(self.time_tab)
        self.frequency_content = self.create_scrollable_area(self.frequency_tab)
        self.summary_content = self.create_scrollable_area(self.summary_tab)

        self.time_figure = Figure(figsize=(13.5, 18), dpi=100)
        self.time_figure_canvas = FigureCanvasTkAgg(self.time_figure, master=self.time_content)
        self.time_figure_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.frequency_figure = Figure(figsize=(13.5, 28), dpi=100)
        self.frequency_figure_canvas = FigureCanvasTkAgg(self.frequency_figure, master=self.frequency_content)
        self.frequency_figure_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.summary_label = ttk.Label(
            self.summary_content,
            text="Wczytaj plik WAV, aby uruchomić analizę.",
            justify=tk.LEFT,
            anchor="w",
            padding=(10, 10),
        )
        self.summary_label.pack(fill=tk.X, padx=10, pady=(5, 10))

        self.metrics_blocks_frame = ttk.Frame(self.summary_content)
        self.metrics_blocks_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        self.root.bind_all("<MouseWheel>", self.on_mousewheel)

        self.draw_placeholder()

    def create_scrollable_area(self, parent):
        container = ttk.Frame(parent)
        container.pack(fill=tk.BOTH, expand=True)

        canvas = tk.Canvas(container, highlightthickness=0)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scrollbar = ttk.Scrollbar(container, orient=tk.VERTICAL, command=canvas.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        canvas.configure(yscrollcommand=scrollbar.set)

        content_frame = ttk.Frame(canvas)
        canvas_window = canvas.create_window((0, 0), window=content_frame, anchor="nw")

        def on_content_configure(event):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def on_canvas_configure(event):
            canvas.itemconfig(canvas_window, width=event.width)

        content_frame.bind("<Configure>", on_content_configure)
        canvas.bind("<Configure>", on_canvas_configure)
        canvas.bind("<Enter>", lambda event: self.set_active_scroll_canvas(canvas))

        return content_frame

    def set_active_scroll_canvas(self, canvas):
        self.active_scroll_canvas = canvas

    def on_mousewheel(self, event):
        if self.active_scroll_canvas is not None:
            self.active_scroll_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def update_params_label(self):
        overlap_ms = self.config.frame_ms - self.config.hop_ms

        if self.config.frame_ms > 0:
            overlap_percent = 100.0 * overlap_ms / self.config.frame_ms
        else:
            overlap_percent = 0.0

        params_text = (
            f"Frame={self.config.frame_ms:.0f} ms, "
            f"hop={self.config.hop_ms:.0f} ms, "
            f"overlap={overlap_ms:.0f} ms ({overlap_percent:.0f}%), "
            f"F0={self.config.f0_min_hz:.0f}-{self.config.f0_max_hz:.0f} Hz, "
            f"okno={self.config.frequency_window_name}, "
            f"fragment={self.config.spectrum_start_sec:.3f} s / "
            f"{self.config.spectrum_length_ms:.1f} ms"
        )
        self.params_label.config(text=params_text)

    def read_frequency_controls(self):
        window_name = self.window_var.get().strip()

        if window_name not in FFT_WINDOW_NAMES:
            messagebox.showerror(
                "Błędne okno",
                "Dozwolone okna: rectangular, triangular, hamming, hann, blackman.",
            )
            return False

        try:
            frame_ms = float(self.frame_ms_var.get().replace(",", "."))
            hop_ms = float(self.hop_ms_var.get().replace(",", "."))
            start_sec = float(self.spectrum_start_var.get().replace(",", "."))
            length_ms = float(self.spectrum_length_var.get().replace(",", "."))
        except ValueError:
            messagebox.showerror(
                "Błędne parametry",
                "Ramka, hop, początek fragmentu i długość fragmentu muszą być liczbami.",
            )
            return False

        if frame_ms <= 0:
            messagebox.showerror(
                "Błędna długość ramki",
                "Długość ramki musi być większa od zera.",
            )
            return False

        if hop_ms <= 0:
            messagebox.showerror(
                "Błędny hop",
                "Hop musi być większy od zera.",
            )
            return False

        if hop_ms > frame_ms:
            messagebox.showerror(
                "Błędny overlap",
                "Hop nie może być większy od długości ramki. "
                "Dla nakładania ramek ustaw hop mniejszy od ramki, np. ramka=20 ms, hop=10 ms.",
            )
            return False

        if start_sec < 0:
            messagebox.showerror(
                "Błędny początek fragmentu",
                "Początek fragmentu nie może być ujemny.",
            )
            return False

        if length_ms <= 0:
            messagebox.showerror(
                "Błędna długość fragmentu",
                "Długość fragmentu musi być większa od zera.",
            )
            return False

        self.config.frequency_window_name = window_name
        self.config.frame_ms = frame_ms
        self.config.hop_ms = hop_ms
        self.config.spectrum_start_sec = start_sec
        self.config.spectrum_length_ms = length_ms

        self.update_params_label()
        return True

    def load_file(self):
        if not self.read_frequency_controls():
            return

        file_path = filedialog.askopenfilename(
            title="Wybierz plik WAV",
            filetypes=[("WAV files", "*.wav")],
        )

        if not file_path:
            return

        self.run_analysis(file_path)

    def recalculate_analysis(self):
        if self.current_file_path is None:
            messagebox.showwarning(
                "Brak pliku",
                "Najpierw wczytaj plik WAV, a potem przelicz analizę.",
            )
            return

        if not self.read_frequency_controls():
            return

        self.run_analysis(self.current_file_path)

    def run_analysis(self, file_path):
        try:
            result = analyze_audio_file(file_path, self.config)
        except Exception as exc:
            messagebox.showerror("Błąd", f"Nie udało się przeanalizować pliku:\n\n{exc}")
            return

        self.current_file_path = file_path
        self.current_result = result

        self.file_label.config(text=file_path)

        self.update_summary(result)
        self.update_metrics_blocks(result)
        self.plot_result(result)

    def export_current_result(self):
        if self.current_result is None:
            messagebox.showwarning("Brak danych", "Najpierw wczytaj i przeanalizuj plik WAV.")
            return

        output_root = filedialog.askdirectory(title="Wybierz katalog główny eksportu")
        if not output_root:
            return

        try:
            exported = export_analysis_bundle(self.current_result, output_root)
        except Exception as exc:
            messagebox.showerror("Błąd eksportu", f"Nie udało się zapisać wyników:\n\n{exc}")
            return

        messagebox.showinfo(
            "Eksport zakończony",
            "Zapisano wyniki analizy do plików CSV i folderów z wykresami.\n\n"
            + "\n".join(exported.values()),
        )

    def draw_placeholder(self):
        self.time_figure.clear()
        ax_time = self.time_figure.add_subplot(111)
        ax_time.text(
            0.5,
            0.5,
            "Brak danych do wyświetlenia.\nWczytaj plik WAV.",
            ha="center",
            va="center",
            fontsize=16,
        )
        ax_time.set_axis_off()
        self.time_figure.tight_layout()
        self.time_figure_canvas.draw()

        self.frequency_figure.clear()
        ax_frequency = self.frequency_figure.add_subplot(111)
        ax_frequency.text(
            0.5,
            0.5,
            "Brak danych częstotliwościowych.\nWczytaj plik WAV.",
            ha="center",
            va="center",
            fontsize=16,
        )
        ax_frequency.set_axis_off()
        self.frequency_figure.tight_layout()
        self.frequency_figure_canvas.draw()

        self.clear_metric_blocks()
        self.add_metric_block(
            "Informacja",
            [
                (
                    "Status",
                    "Po wczytaniu pliku tutaj pojawią się pogrupowane parametry czasowe, "
                    "częstotliwościowe, cepstralne oraz podsumowanie klasyfikacji.",
                )
            ],
        )

    def format_optional(self, value, digits=2):
        if value is None:
            return "brak"

        try:
            value = float(value)
        except (TypeError, ValueError):
            return str(value)

        if not np.isfinite(value):
            return "brak"

        return f"{value:.{digits}f}"

    def clear_metric_blocks(self):
        for child in self.metrics_blocks_frame.winfo_children():
            child.destroy()

    def add_metric_block(self, title, rows):
        block = ttk.LabelFrame(self.metrics_blocks_frame, text=title, padding=(12, 8))
        block.pack(fill=tk.X, expand=True, padx=4, pady=7)

        block.columnconfigure(0, weight=0)
        block.columnconfigure(1, weight=1)

        row_index = 0

        for item in rows:
            if isinstance(item, str):
                label = ttk.Label(
                    block,
                    text=item,
                    justify=tk.LEFT,
                    anchor="w",
                    wraplength=1180,
                )
                label.grid(
                    row=row_index,
                    column=0,
                    columnspan=2,
                    sticky="ew",
                    padx=4,
                    pady=3,
                )
                row_index += 1
                continue

            name, value = item

            name_label = ttk.Label(
                block,
                text=str(name),
                anchor="w",
                width=38,
            )
            name_label.grid(
                row=row_index,
                column=0,
                sticky="nw",
                padx=(4, 18),
                pady=3,
            )

            value_label = ttk.Label(
                block,
                text=str(value),
                anchor="w",
                justify=tk.LEFT,
                wraplength=980,
            )
            value_label.grid(
                row=row_index,
                column=1,
                sticky="ew",
                padx=4,
                pady=3,
            )

            row_index += 1

    def update_summary(self, result: AnalysisResult):
        s = result.summary

        text = (
            f"Plik: {s.get('file_name')}\n"
            f"Czas trwania: {self.format_optional(s.get('duration_sec'))} s | "
            f"Próbkowanie: {s.get('sample_rate_hz')} Hz | "
            f"Liczba próbek: {s.get('num_samples')} | "
            f"Liczba ramek: {s.get('num_frames')}\n"
            f"Frame / hop: {self.format_optional(s.get('frame_ms'), 0)} ms / "
            f"{self.format_optional(s.get('hop_ms'), 0)} ms | "
            f"Okno: {s.get('frequency_window_name')} | "
            f"Klasyfikacja klipu: {s.get('overall_clip_label')} "
            f"({100.0 * float(s.get('overall_clip_confidence', 0.0)):.1f}%)"
        )

        self.summary_label.config(text=text)

    def update_metrics_blocks(self, result: AnalysisResult):
        self.clear_metric_blocks()

        s = result.summary
        clip = result.clip_features_global

        frame_ms = float(s.get("frame_ms", 0.0))
        hop_ms = float(s.get("hop_ms", 0.0))
        overlap_ms = frame_ms - hop_ms

        if frame_ms > 0:
            overlap_percent = 100.0 * overlap_ms / frame_ms
        else:
            overlap_percent = 0.0

        self.add_metric_block(
            "Parametry w dziedzinie czasu na poziomie klipu",
            [
                ("VSTD", self.format_optional(clip.get("VSTD"), digits=6)),
                ("VDR", self.format_optional(clip.get("VDR"), digits=6)),
                ("VU", self.format_optional(clip.get("VU"), digits=6)),
                ("LSTER", self.format_optional(clip.get("LSTER"), digits=6)),
                ("EnergyEntropy", self.format_optional(clip.get("EnergyEntropy"), digits=6)),
                ("ZSTD", self.format_optional(clip.get("ZSTD"), digits=6)),
                ("HZCRR", self.format_optional(clip.get("HZCRR"), digits=6)),
                ("PauseRatio", self.format_optional(clip.get("PauseRatio"), digits=6)),
                ("VoicedRatio", self.format_optional(clip.get("VoicedRatio"), digits=6)),
                ("CrestFactor", self.format_optional(clip.get("CrestFactor"), digits=6)),
            ],
        )

        self.add_metric_block(
            "F0 — porównanie metod",
            [
                ("Mean F0 autocorrelation [Hz]", self.format_optional(s.get("mean_f0_autocorr_hz"), digits=6)),
                ("Median F0 autocorrelation [Hz]", self.format_optional(s.get("median_f0_autocorr_hz"), digits=6)),
                ("Mean F0 AMDF [Hz]", self.format_optional(s.get("mean_f0_amdf_hz"), digits=6)),
                ("Median F0 AMDF [Hz]", self.format_optional(s.get("median_f0_amdf_hz"), digits=6)),
                ("Mean F0 cepstrum [Hz]", self.format_optional(s.get("mean_f0_cepstrum_hz"), digits=6)),
                ("Median F0 cepstrum [Hz]", self.format_optional(s.get("median_f0_cepstrum_hz"), digits=6)),
                ("Mean cepstrum confidence", self.format_optional(s.get("mean_cepstrum_confidence"), digits=6)),
            ],
        )

        self.add_metric_block(
            "Parametry FFT wybranego fragmentu",
            [
                ("Okno", s.get("frequency_window_name")),
                ("Początek fragmentu [s]", self.format_optional(s.get("spectrum_start_sec"), digits=6)),
                ("Długość fragmentu [ms]", self.format_optional(s.get("spectrum_length_ms"), digits=6)),
                ("Liczba próbek fragmentu", s.get("selected_fragment_samples")),
                ("Liczba koszyków FFT", s.get("spectrum_bins")),
                ("Peak frequency [Hz]", self.format_optional(s.get("spectrum_peak_frequency_hz"), digits=6)),
                ("Peak magnitude", self.format_optional(s.get("spectrum_peak_magnitude"), digits=6)),
                ("Peak power [dB]", self.format_optional(s.get("spectrum_peak_power_db"), digits=6)),
            ],
        )

        self.add_metric_block(
            "Spektrogram",
            [
                ("Okno", s.get("frequency_window_name")),
                ("Ramka spektrogramu [ms]", self.format_optional(s.get("spectrogram_frame_ms"), digits=6)),
                ("Hop spektrogramu [ms]", self.format_optional(s.get("spectrogram_hop_ms"), digits=6)),
                ("Overlap spektrogramu [ms]", self.format_optional(overlap_ms, digits=6)),
                ("Overlap spektrogramu [%]", self.format_optional(overlap_percent, digits=2)),
                ("Liczba ramek spektrogramu", s.get("spectrogram_time_bins")),
                ("Liczba częstotliwości spektrogramu", s.get("spectrogram_frequency_bins")),
                ("Peak time [s]", self.format_optional(s.get("spectrogram_peak_time_sec"), digits=6)),
                ("Peak frequency [Hz]", self.format_optional(s.get("spectrogram_peak_frequency_hz"), digits=6)),
                ("Peak power [dB]", self.format_optional(s.get("spectrogram_peak_power_db"), digits=6)),
            ],
        )

        self.add_metric_block(
            "Cepstrum",
            [
                ("Liczba wartości cepstrum", s.get("cepstrum_values_count")),
                ("Minimalna quefrency dla F0 [ms]", self.format_optional(s.get("cepstrum_quefrency_min_ms"), digits=6)),
                ("Maksymalna quefrency dla F0 [ms]", self.format_optional(s.get("cepstrum_quefrency_max_ms"), digits=6)),
            ],
        )

        self.add_metric_block(
            "Parametry w dziedzinie częstotliwości na poziomie ramki",
            [
                ("Mean Spectral Centroid [Hz]", self.format_optional(s.get("mean_spectral_centroid_hz"), digits=6)),
                ("Median Spectral Centroid [Hz]", self.format_optional(s.get("median_spectral_centroid_hz"), digits=6)),
                ("Min Spectral Centroid [Hz]", self.format_optional(s.get("min_spectral_centroid_hz"), digits=6)),
                ("Max Spectral Centroid [Hz]", self.format_optional(s.get("max_spectral_centroid_hz"), digits=6)),
                ("Mean Effective Bandwidth [Hz]", self.format_optional(s.get("mean_effective_bandwidth_hz"), digits=6)),
                ("Median Effective Bandwidth [Hz]", self.format_optional(s.get("median_effective_bandwidth_hz"), digits=6)),
                ("Mean Spectral Flatness", self.format_optional(s.get("mean_spectral_flatness"), digits=6)),
                ("Median Spectral Flatness", self.format_optional(s.get("median_spectral_flatness"), digits=6)),
                ("Mean Spectral Crest Factor", self.format_optional(s.get("mean_spectral_crest_factor"), digits=6)),
                ("Median Spectral Crest Factor", self.format_optional(s.get("median_spectral_crest_factor"), digits=6)),
            ],
        )

        self.add_metric_block(
            "Progi i ustawienia analizy",
            [
                ("frame_ms", self.format_optional(s.get("frame_ms"), digits=6)),
                ("hop_ms", self.format_optional(s.get("hop_ms"), digits=6)),
                ("overlap_ms", self.format_optional(overlap_ms, digits=6)),
                ("overlap_percent", self.format_optional(overlap_percent, digits=2)),
                ("silence_volume_threshold", self.format_optional(s.get("silence_volume_threshold"), digits=6)),
                ("silence_zcr_threshold", self.format_optional(s.get("silence_zcr_threshold"), digits=6)),
                ("voiced_volume_threshold", self.format_optional(s.get("voiced_volume_threshold"), digits=6)),
                ("voiced_zcr_threshold", self.format_optional(s.get("voiced_zcr_threshold"), digits=6)),
                ("autocorr_peak_threshold", self.format_optional(s.get("autocorr_peak_threshold"), digits=6)),
                ("amdf_conf_threshold", self.format_optional(s.get("amdf_conf_threshold"), digits=6)),
                ("classification_margin", self.format_optional(s.get("classification_margin"), digits=6)),
                ("uncertain_confidence_threshold", self.format_optional(s.get("uncertain_confidence_threshold"), digits=6)),
            ],
        )

        assumption_rows = []
        for assumption in result.assumptions:
            assumption_rows.append(f"• {assumption}")

        self.add_metric_block(
            "Założenia implementacyjne",
            assumption_rows,
        )

    def populate_time_figure(self, result: AnalysisResult):
        self.time_figure.clear()
        axes = self.time_figure.subplots(6, 1, sharex=False)

        plot_waveform_panel(axes[0], result)
        plot_volume_panel(axes[1], result)
        plot_ste_panel(axes[2], result)
        plot_zcr_panel(axes[3], result)
        plot_voicing_class_panel(axes[4], result)
        plot_f0_comparison_panel(axes[5], result)

        self.time_figure.tight_layout(pad=2.0)

    def populate_frequency_figure(self, result: AnalysisResult):
        self.frequency_figure.clear()
        axes = self.frequency_figure.subplots(8, 1, sharex=False)

        plot_selected_fragment_panel(axes[0], result)
        plot_fft_spectrum_panel(axes[1], result)
        plot_cepstrum_panel(axes[2], result)
        plot_spectrogram_panel(axes[3], result, fig=self.frequency_figure)
        plot_spectral_centroid_panel(axes[4], result)
        plot_effective_bandwidth_panel(axes[5], result)
        plot_spectral_flatness_panel(axes[6], result)
        plot_spectral_crest_factor_panel(axes[7], result)

        self.frequency_figure.tight_layout(pad=2.0)

    def plot_result(self, result: AnalysisResult):
        self.populate_time_figure(result)
        self.time_figure_canvas.draw()

        self.populate_frequency_figure(result)
        self.frequency_figure_canvas.draw()


def main():
    root = tk.Tk()

    style = ttk.Style()
    try:
        style.theme_use("clam")
    except Exception:
        pass

    AudioAnalyzerGUI(root)
    root.mainloop()