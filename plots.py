import numpy as np

from dsp import (
    fft_spectrum,
    spectrogram
)


def clear_axis(ax):
    """Clear a Matplotlib axis before drawing."""
    ax.clear()


def plot_time_domain(ax, samples, sample_rate):
    """
    Plot the real and imaginary components
    of a complex IQ signal.
    """

    ax.clear()

    samples = np.asarray(samples)

    if len(samples) == 0:
        ax.set_title("Time Domain")
        return

    # Only display a manageable portion
    # of a very large recording.
    max_points = 5000

    display_samples = samples[:max_points]

    time = np.arange(
        len(display_samples)
    ) / sample_rate

    ax.plot(
        time,
        display_samples.real,
        label="I"
    )

    ax.plot(
        time,
        display_samples.imag,
        label="Q"
    )

    ax.set_title(
        "Time-Domain Signal"
    )

    ax.set_xlabel(
        "Time (s)"
    )

    ax.set_ylabel(
        "Amplitude"
    )

    ax.legend(
        loc="upper right"
    )

    ax.grid(
        True,
        alpha=0.3
    )


def plot_spectrum(ax, samples, sample_rate):
    """
    Plot FFT magnitude spectrum.
    """

    ax.clear()

    frequencies, magnitude_db = fft_spectrum(
        samples,
        sample_rate
    )

    if len(frequencies) == 0:
        ax.set_title("Spectrum")
        return

    ax.plot(
        frequencies,
        magnitude_db
    )

    ax.set_title(
        "FFT Spectrum"
    )

    ax.set_xlabel(
        "Frequency (Hz)"
    )

    ax.set_ylabel(
        "Magnitude (dB)"
    )

    ax.grid(
        True,
        alpha=0.3
    )


def plot_waterfall(ax, samples, sample_rate):
    """
    Plot a time-frequency waterfall/spectrogram.
    """

    ax.clear()

    frequencies, times, magnitude_db = spectrogram(
        samples,
        sample_rate
    )

    if magnitude_db.size == 0:
        ax.set_title("Waterfall")
        return

    ax.pcolormesh(
        times,
        frequencies,
        magnitude_db,
        shading="auto"
    )

    ax.set_title(
        "Waterfall / Spectrogram"
    )

    ax.set_xlabel(
        "Time (s)"
    )

    ax.set_ylabel(
        "Frequency (Hz)"
    )


def plot_constellation(ax, samples):
    """
    Plot the I/Q constellation diagram.
    """

    ax.clear()

    samples = np.asarray(samples)

    if len(samples) == 0:
        ax.set_title("Constellation")
        return

    # Don't plot millions of points.
    # Take at most 5000 evenly spaced samples.
    max_points = 5000

    if len(samples) > max_points:

        indices = np.linspace(
            0,
            len(samples) - 1,
            max_points,
            dtype=int
        )

        display_samples = samples[
            indices
        ]

    else:

        display_samples = samples

    ax.scatter(
        display_samples.real,
        display_samples.imag,
        s=4,
        alpha=0.5
    )

    ax.set_title(
        "I/Q Constellation"
    )

    ax.set_xlabel(
        "In-Phase (I)"
    )

    ax.set_ylabel(
        "Quadrature (Q)"
    )

    ax.grid(
        True,
        alpha=0.3
    )

    ax.set_aspect(
        "equal",
        adjustable="box"
    )