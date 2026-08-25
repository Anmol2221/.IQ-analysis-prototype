import numpy as np
from scipy import signal


def remove_dc(samples):
    """
    Remove the DC component from the signal.
    """
    samples = np.asarray(samples, dtype=np.complex64)

    return samples - np.mean(samples)


def normalize(samples):
    """
    Normalize signal amplitude so the maximum magnitude is 1.
    """
    samples = np.asarray(samples, dtype=np.complex64)

    maximum = np.max(np.abs(samples))

    if maximum == 0:
        return samples

    return samples / maximum


def preprocess(samples):
    """
    Basic preprocessing pipeline:
        1. Convert to complex
        2. Remove DC
        3. Normalize amplitude
    """
    samples = np.asarray(
        samples,
        dtype=np.complex64
    )

    samples = remove_dc(samples)
    samples = normalize(samples)

    return samples


def lowpass_filter(samples, sample_rate, cutoff=None):
    """
    Apply a Butterworth low-pass filter to a complex signal.

    cutoff:
        Cutoff frequency in Hz.

    If cutoff is not provided, use 20% of the sample rate.
    """

    samples = np.asarray(
        samples,
        dtype=np.complex64
    )

    if cutoff is None:
        cutoff = sample_rate * 0.2

    nyquist = sample_rate / 2

    if cutoff >= nyquist:
        return samples

    normalized_cutoff = cutoff / nyquist

    b, a = signal.butter(
        5,
        normalized_cutoff,
        btype="low"
    )

    # Filter I and Q separately
    i_filtered = signal.filtfilt(
        b,
        a,
        samples.real
    )

    q_filtered = signal.filtfilt(
        b,
        a,
        samples.imag
    )

    return (
        i_filtered + 1j * q_filtered
    ).astype(np.complex64)


def fft_spectrum(samples, sample_rate):
    """
    Calculate the frequency spectrum of a complex signal.

    Returns:
        frequencies
        magnitude_db
    """

    samples = np.asarray(
        samples,
        dtype=np.complex64
    )

    n = len(samples)

    if n == 0:
        return np.array([]), np.array([])

    window = np.hanning(n)

    spectrum = np.fft.fftshift(
        np.fft.fft(
            samples * window
        )
    )

    frequencies = np.fft.fftshift(
        np.fft.fftfreq(
            n,
            d=1 / sample_rate
        )
    )

    magnitude = np.abs(spectrum)

    magnitude_db = 20 * np.log10(
        magnitude + 1e-12
    )

    return frequencies, magnitude_db


def spectrogram(samples, sample_rate):
    """
    Calculate a time-frequency representation
    for the complex signal.

    Returns:
        frequencies
        times
        magnitude_db
    """

    samples = np.asarray(
        samples,
        dtype=np.complex64
    )

    frequencies, times, values = signal.stft(
        samples,
        fs=sample_rate,
        nperseg=1024,
        noverlap=768,
        return_onesided=False
    )

    # Center negative and positive frequencies
    frequencies = np.fft.fftshift(
        frequencies
    )

    values = np.fft.fftshift(
        values,
        axes=0
    )

    magnitude_db = 20 * np.log10(
        np.abs(values) + 1e-12
    )

    return (
        frequencies,
        times,
        magnitude_db
    )


def instantaneous_phase(samples):
    """
    Calculate unwrapped instantaneous phase.
    """

    samples = np.asarray(
        samples,
        dtype=np.complex64
    )

    phase = np.angle(samples)

    return np.unwrap(phase)


def instantaneous_frequency(
    samples,
    sample_rate
):
    """
    Estimate instantaneous frequency
    from the phase of a complex IQ signal.
    """

    phase = instantaneous_phase(
        samples
    )

    frequency = (
        np.diff(phase)
        * sample_rate
        / (2 * np.pi)
    )

    return frequency


def estimate_snr(samples):
    """
    Rough heuristic SNR estimate.

    This is NOT a precision SNR measurement.
    It is only intended as an approximate
    signal-quality indicator for the prototype GUI.
    """

    samples = np.asarray(
        samples,
        dtype=np.complex64
    )

    power = np.mean(
        np.abs(samples) ** 2
    )

    if power <= 0:
        return 0.0

    magnitude = np.abs(samples)

    # Estimate slowly varying signal magnitude
    smooth = signal.medfilt(
        magnitude,
        kernel_size=5
    )

    noise = np.mean(
        (magnitude - smooth) ** 2
    )

    if noise <= 1e-12:
        return 100.0

    snr = 10 * np.log10(
        power / noise
    )

    return float(snr)