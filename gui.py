import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path

import numpy as np

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from loader import load_signal, normalize
from dsp import preprocess, estimate_snr
from classifier import ModulationClassifier

from plots import (
    plot_time_domain,
    plot_spectrum,
    plot_waterfall,
    plot_constellation
)


class SignalAnalyzerGUI:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "Automated Signal Analyzer"
        )

        self.root.geometry(
            "1400x900"
        )

        self.root.minsize(
            1100,
            700
        )

        self.samples = None
        self.sample_rate = None
        self.current_file = None

        # --------------------------------------------------
        # Load trained ML model
        # --------------------------------------------------

        try:

            self.classifier = ModulationClassifier()

            self.model_status = (
                "Model: Loaded"
            )

        except Exception as error:

            self.classifier = None

            self.model_status = (
                "Model: Not Loaded"
            )

            print(
                "Model loading error:",
                error
            )

        # --------------------------------------------------
        # Build GUI
        # --------------------------------------------------

        self.build_gui()


    # ======================================================
    # GUI
    # ======================================================

    def build_gui(self):

        # --------------------------------------------------
        # Main container
        # --------------------------------------------------

        main_frame = tk.Frame(
            self.root,
            padx=10,
            pady=10
        )

        main_frame.pack(
            fill=tk.BOTH,
            expand=True
        )

        # --------------------------------------------------
        # Title
        # --------------------------------------------------

        title = tk.Label(
            main_frame,
            text="AUTOMATED SIGNAL ANALYZER",
            font=("Arial", 20, "bold")
        )

        title.pack(
            pady=(0, 10)
        )

        # --------------------------------------------------
        # File selection
        # --------------------------------------------------

        file_frame = tk.Frame(
            main_frame
        )

        file_frame.pack(
            fill=tk.X,
            pady=5
        )

        tk.Label(
            file_frame,
            text="Signal File:",
            font=("Arial", 11, "bold")
        ).pack(
            side=tk.LEFT,
            padx=(0, 5)
        )

        self.file_entry = tk.Entry(
            file_frame,
            font=("Arial", 10)
        )

        self.file_entry.pack(
            side=tk.LEFT,
            fill=tk.X,
            expand=True,
            padx=5
        )

        browse_button = tk.Button(
            file_frame,
            text="Browse",
            width=12,
            command=self.browse_file
        )

        browse_button.pack(
            side=tk.LEFT,
            padx=5
        )

        # --------------------------------------------------
        # Sample rate
        # --------------------------------------------------

        settings_frame = tk.Frame(
            main_frame
        )

        settings_frame.pack(
            fill=tk.X,
            pady=5
        )

        tk.Label(
            settings_frame,
            text="IQ Sample Rate (Hz):",
            font=("Arial", 10)
        ).pack(
            side=tk.LEFT
        )

        self.sample_rate_entry = tk.Entry(
            settings_frame,
            width=15
        )

        self.sample_rate_entry.insert(
            0,
            "1000000"
        )

        self.sample_rate_entry.pack(
            side=tk.LEFT,
            padx=8
        )

        # --------------------------------------------------
        # Analyze button
        # --------------------------------------------------

        analyze_button = tk.Button(
            main_frame,
            text="ANALYZE SIGNAL",
            font=("Arial", 12, "bold"),
            height=2,
            command=self.analyze_signal
        )

        analyze_button.pack(
            fill=tk.X,
            pady=8
        )

        # --------------------------------------------------
        # Results
        # --------------------------------------------------

        result_frame = tk.LabelFrame(
            main_frame,
            text="Analysis Results",
            padx=10,
            pady=8
        )

        result_frame.pack(
            fill=tk.X,
            pady=5
        )

        # Modulation

        self.modulation_label = tk.Label(
            result_frame,
            text="Modulation: ---",
            font=("Arial", 12, "bold")
        )

        self.modulation_label.grid(
            row=0,
            column=0,
            sticky="w",
            padx=15
        )

        # Confidence

        self.confidence_label = tk.Label(
            result_frame,
            text="Confidence: ---",
            font=("Arial", 12)
        )

        self.confidence_label.grid(
            row=0,
            column=1,
            sticky="w",
            padx=15
        )

        # SNR

        self.snr_label = tk.Label(
            result_frame,
            text="Estimated SNR: ---",
            font=("Arial", 12)
        )

        self.snr_label.grid(
            row=1,
            column=0,
            sticky="w",
            padx=15
        )

        # Samples

        self.samples_label = tk.Label(
            result_frame,
            text="Samples: ---",
            font=("Arial", 12)
        )

        self.samples_label.grid(
            row=1,
            column=1,
            sticky="w",
            padx=15
        )

        # Sample rate

        self.rate_label = tk.Label(
            result_frame,
            text="Sample Rate: ---",
            font=("Arial", 12)
        )

        self.rate_label.grid(
            row=2,
            column=0,
            sticky="w",
            padx=15
        )

        # Model

        self.model_label = tk.Label(
            result_frame,
            text=self.model_status,
            font=("Arial", 12)
        )

        self.model_label.grid(
            row=2,
            column=1,
            sticky="w",
            padx=15
        )

        # --------------------------------------------------
        # Matplotlib Figure
        # --------------------------------------------------

        self.figure = Figure(
            figsize=(12, 8),
            dpi=100
        )

        self.ax_time = self.figure.add_subplot(
            221
        )

        self.ax_spectrum = self.figure.add_subplot(
            222
        )

        self.ax_waterfall = self.figure.add_subplot(
            223
        )

        self.ax_constellation = self.figure.add_subplot(
            224
        )

        self.figure.tight_layout(
            pad=3
        )

        self.canvas = FigureCanvasTkAgg(
            self.figure,
            master=main_frame
        )

        self.canvas.get_tk_widget().pack(
            fill=tk.BOTH,
            expand=True,
            pady=5
        )

        # --------------------------------------------------
        # Status bar
        # --------------------------------------------------

        self.status_label = tk.Label(
            main_frame,
            text="Ready",
            anchor="w",
            relief=tk.SUNKEN
        )

        self.status_label.pack(
            fill=tk.X
        )


    # ======================================================
    # Browse
    # ======================================================

    def browse_file(self):

        filename = filedialog.askopenfilename(
            title="Select Signal File",
            filetypes=[
                (
                    "Signal Files",
                    "*.iq *.wav"
                ),
                (
                    "IQ Files",
                    "*.iq"
                ),
                (
                    "WAV Files",
                    "*.wav"
                ),
                (
                    "All Files",
                    "*.*"
                )
            ]
        )

        if filename:

            self.current_file = filename

            self.file_entry.delete(
                0,
                tk.END
            )

            self.file_entry.insert(
                0,
                filename
            )

            self.status_label.config(
                text=f"Selected: {Path(filename).name}"
            )


    # ======================================================
    # Analyze
    # ======================================================

    def analyze_signal(self):

        filename = self.file_entry.get().strip()

        if not filename:

            messagebox.showwarning(
                "No File",
                "Please select an IQ or WAV file."
            )

            return

        if not Path(filename).exists():

            messagebox.showerror(
                "File Error",
                "The selected file does not exist."
            )

            return

        try:

            self.status_label.config(
                text="Loading signal..."
            )

            self.root.update_idletasks()

            # ------------------------------------------------
            # Determine sample rate
            # ------------------------------------------------

            if filename.lower().endswith(
                ".iq"
            ):

                try:

                    sample_rate = float(
                        self.sample_rate_entry.get()
                    )

                except ValueError:

                    raise ValueError(
                        "Enter a valid IQ sample rate."
                    )

            else:

                # WAV sample rate is obtained
                # automatically from the file.

                sample_rate = None

            # ------------------------------------------------
            # Load signal
            # ------------------------------------------------

            samples, actual_sample_rate = load_signal(
                filename,
                sample_rate
            )

            # ------------------------------------------------
            # Normalize
            # ------------------------------------------------

            samples = normalize(
                samples
            )

            # ------------------------------------------------
            # DSP preprocessing
            # ------------------------------------------------

            self.status_label.config(
                text="Preprocessing signal..."
            )

            self.root.update_idletasks()

            samples = preprocess(
                samples
            )

            self.samples = samples

            self.sample_rate = (
                actual_sample_rate
            )

            # ------------------------------------------------
            # Update information
            # ------------------------------------------------

            self.samples_label.config(
                text=(
                    f"Samples: "
                    f"{len(samples):,}"
                )
            )

            self.rate_label.config(
                text=(
                    f"Sample Rate: "
                    f"{self.sample_rate:,.0f} Hz"
                )
            )

            # ------------------------------------------------
            # Estimate SNR
            # ------------------------------------------------

            snr = estimate_snr(
                samples
            )

            self.snr_label.config(
                text=(
                    f"Estimated SNR: "
                    f"{snr:.2f} dB"
                )
            )

            # ------------------------------------------------
            # Plot signal
            # ------------------------------------------------

            self.status_label.config(
                text="Generating plots..."
            )

            self.root.update_idletasks()

            plot_time_domain(
                self.ax_time,
                samples,
                self.sample_rate
            )

            plot_spectrum(
                self.ax_spectrum,
                samples,
                self.sample_rate
            )

            plot_waterfall(
                self.ax_waterfall,
                samples,
                self.sample_rate
            )

            plot_constellation(
                self.ax_constellation,
                samples
            )

            self.figure.tight_layout(
                pad=3
            )

            self.canvas.draw()

            # ------------------------------------------------
            # ML Classification
            # ------------------------------------------------

            if self.classifier is None:

                self.modulation_label.config(
                    text="Modulation: MODEL NOT FOUND"
                )

                self.confidence_label.config(
                    text="Confidence: ---"
                )

            else:

                self.status_label.config(
                    text="Running modulation classifier..."
                )

                self.root.update_idletasks()

                prediction, confidence = (
                    self.classifier.predict(
                        samples,
                        self.sample_rate
                    )
                )

                self.modulation_label.config(
                    text=(
                        f"Modulation: "
                        f"{prediction}"
                    )
                )

                self.confidence_label.config(
                    text=(
                        f"Confidence: "
                        f"{confidence * 100:.2f}%"
                    )
                )

            # ------------------------------------------------
            # Finished
            # ------------------------------------------------

            self.status_label.config(
                text=(
                    f"Analysis complete: "
                    f"{Path(filename).name}"
                )
            )

        except Exception as error:

            self.status_label.config(
                text="Analysis failed."

            )

            messagebox.showerror(
                "Analysis Error",
                str(error)
            )


# ==========================================================
# Standalone execution
# ==========================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = SignalAnalyzerGUI(
        root
    )

    root.mainloop()