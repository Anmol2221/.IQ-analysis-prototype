import wave
from pathlib import Path

import numpy as np


def normalize(samples):
    """
    Normalize signal amplitude so that the
    maximum magnitude is approximately 1.
    """

    samples = np.asarray(samples)

    if len(samples) == 0:
        return samples

    maximum = np.max(np.abs(samples))

    if maximum == 0:
        return samples

    return samples / maximum


def load_iq(filename, sample_rate=None):
    """
    Load a raw .IQ file.

    Assumes the file contains interleaved
    float32 I/Q samples:

        I0, Q0, I1, Q1, I2, Q2, ...

    sample_rate must be supplied because raw
    IQ files normally do not contain metadata.
    """

    if sample_rate is None:
        raise ValueError(
            "Sample rate is required for raw IQ files."
        )

    data = np.fromfile(
        filename,
        dtype=np.float32
    )

    if len(data) < 2:
        raise ValueError(
            "IQ file does not contain enough samples."
        )

    # Make sure I/Q pairs are complete
    data = data[:len(data) - (len(data) % 2)]

    i_samples = data[0::2]
    q_samples = data[1::2]

    samples = (
        i_samples + 1j * q_samples
    ).astype(np.complex64)

    return samples, float(sample_rate)


def load_wav(filename):
    """
    Load a WAV file.

    Supports:
        - Mono WAV
        - Stereo WAV
        - Stereo I/Q WAV

    For stereo files:
        Channel 0 -> I
        Channel 1 -> Q
    """

    with wave.open(
        str(filename),
        "rb"
    ) as wav:

        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frame_count = wav.getnframes()

        raw_data = wav.readframes(
            frame_count
        )

    # Determine integer format
    if sample_width == 1:

        data = np.frombuffer(
            raw_data,
            dtype=np.uint8
        )

        # Convert unsigned 8-bit to centered float
        data = (
            data.astype(np.float32) - 128
        ) / 128.0

    elif sample_width == 2:

        data = np.frombuffer(
            raw_data,
            dtype=np.int16
        ).astype(np.float32)

        data /= 32768.0

    elif sample_width == 4:

        data = np.frombuffer(
            raw_data,
            dtype=np.int32
        ).astype(np.float32)

        data /= 2147483648.0

    else:

        raise ValueError(
            f"Unsupported WAV sample width: "
            f"{sample_width} bytes"
        )

    # --------------------------------------------------
    # Mono
    # --------------------------------------------------

    if channels == 1:

        samples = data.astype(
            np.complex64
        )

    # --------------------------------------------------
    # Stereo
    # --------------------------------------------------

    elif channels == 2:

        data = data.reshape(
            -1,
            2
        )

        i_samples = data[:, 0]
        q_samples = data[:, 1]

        samples = (
            i_samples
            + 1j * q_samples
        ).astype(np.complex64)

    else:

        raise ValueError(
            "Only mono and stereo WAV files "
            "are supported."
        )

    return samples, float(sample_rate)


def load_signal(filename, sample_rate=None):
    """
    Automatically load either an IQ or WAV file.

    Returns:
        samples
        sample_rate
    """

    path = Path(filename)

    if not path.exists():

        raise FileNotFoundError(
            f"File not found: {filename}"
        )

    extension = path.suffix.lower()

    if extension == ".iq":

        return load_iq(
            filename,
            sample_rate
        )

    elif extension == ".wav":

        return load_wav(
            filename
        )

    else:

        raise ValueError(
            "Unsupported file type. "
            "Please select a .IQ or .WAV file."
        )