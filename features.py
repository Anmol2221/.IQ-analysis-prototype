import numpy as np

from scipy.stats import skew, kurtosis

from dsp import instantaneous_frequency


def histogram_features(
    values,
    bins,
    value_range
):
    """
    Create normalized histogram features.
    """

    hist, _ = np.histogram(
        values,
        bins=bins,
        range=value_range
    )

    total = np.sum(hist)

    if total > 0:
        hist = hist / total

    return hist


def extract_features(
    samples,
    sample_rate
):
    """
    Extract a feature vector for modulation classification.
    """

    samples = np.asarray(
        samples,
        dtype=np.complex64
    )

    # Limit amount of data used
    if len(samples) > 50000:
        samples = samples[:50000]

    amplitude = np.abs(samples)

    phase = np.angle(samples)

    # Phase difference
    phase_difference = np.angle(
        samples[1:] *
        np.conj(samples[:-1])
    )

    # Instantaneous frequency
    inst_freq = instantaneous_frequency(
        samples,
        sample_rate
    )

    # Normalize frequency relative to sample rate
    normalized_frequency = (
        inst_freq / sample_rate
    )

    features = []

    # --------------------------------------------------
    # Amplitude statistics
    # --------------------------------------------------

    features.extend([
        np.mean(amplitude),
        np.std(amplitude),
        skew(amplitude),
        kurtosis(amplitude),
        np.max(amplitude),
        np.percentile(amplitude, 25),
        np.percentile(amplitude, 50),
        np.percentile(amplitude, 75)
    ])

    # --------------------------------------------------
    # Phase statistics
    # --------------------------------------------------

    features.extend([
        np.mean(phase),
        np.std(phase),
        skew(phase),
        kurtosis(phase)
    ])

    # --------------------------------------------------
    # Phase difference statistics
    # --------------------------------------------------

    features.extend([
        np.mean(phase_difference),
        np.std(phase_difference),
        skew(phase_difference),
        kurtosis(phase_difference)
    ])

    # --------------------------------------------------
    # Instantaneous frequency
    # --------------------------------------------------

    features.extend([
        np.mean(normalized_frequency),
        np.std(normalized_frequency),
        skew(normalized_frequency),
        kurtosis(normalized_frequency)
    ])

    # --------------------------------------------------
    # Amplitude histogram
    # --------------------------------------------------

    amp_hist = histogram_features(
        amplitude,
        bins=20,
        value_range=(0, 1)
    )

    features.extend(
        amp_hist.tolist()
    )

    # --------------------------------------------------
    # Phase histogram
    # --------------------------------------------------

    phase_hist = histogram_features(
        phase,
        bins=24,
        value_range=(-np.pi, np.pi)
    )

    features.extend(
        phase_hist.tolist()
    )

    # --------------------------------------------------
    # Phase difference histogram
    # --------------------------------------------------

    diff_hist = histogram_features(
        phase_difference,
        bins=24,
        value_range=(-np.pi, np.pi)
    )

    features.extend(
        diff_hist.tolist()
    )

    # --------------------------------------------------
    # Frequency histogram
    # --------------------------------------------------

    freq_hist = histogram_features(
        normalized_frequency,
        bins=24,
        value_range=(-0.5, 0.5)
    )

    features.extend(
        freq_hist.tolist()
    )

    return np.asarray(
        features,
        dtype=np.float32
    )