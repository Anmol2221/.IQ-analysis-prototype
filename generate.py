import numpy as np
from pathlib import Path


# ==========================================================
# SETTINGS
# ==========================================================

SAMPLE_RATE = 1_000_000
SYMBOL_RATE = 100_000
NUM_SYMBOLS = 20_000

SAMPLES_PER_SYMBOL = SAMPLE_RATE // SYMBOL_RATE

OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================================
# COMMON NOISE FUNCTION
# ==========================================================

def add_noise(signal, noise_level=0.08):

    noise = (
        np.random.randn(len(signal))
        + 1j * np.random.randn(len(signal))
    ) * noise_level

    return signal + noise


# ==========================================================
# BPSK
# ==========================================================

def generate_bpsk():

    bits = np.random.randint(
        0,
        2,
        NUM_SYMBOLS
    )

    symbols = 2 * bits - 1

    iq = np.repeat(
        symbols,
        SAMPLES_PER_SYMBOL
    ).astype(np.complex64)

    return add_noise(iq)


# ==========================================================
# QPSK
# ==========================================================

def generate_qpsk():

    bits_i = np.random.randint(
        0,
        2,
        NUM_SYMBOLS
    )

    bits_q = np.random.randint(
        0,
        2,
        NUM_SYMBOLS
    )

    i = 2 * bits_i - 1
    q = 2 * bits_q - 1

    symbols = (
        i + 1j * q
    ) / np.sqrt(2)

    iq = np.repeat(
        symbols,
        SAMPLES_PER_SYMBOL
    )

    return add_noise(iq)


# ==========================================================
# 8-PSK
# ==========================================================

def generate_8psk():

    symbol_indices = np.random.randint(
        0,
        8,
        NUM_SYMBOLS
    )

    phase = (
        2 * np.pi * symbol_indices / 8
    )

    symbols = np.exp(
        1j * phase
    )

    iq = np.repeat(
        symbols,
        SAMPLES_PER_SYMBOL
    )

    return add_noise(iq)


# ==========================================================
# 2-FSK
# ==========================================================

def generate_2fsk():

    bits = np.random.randint(
        0,
        2,
        NUM_SYMBOLS
    )

    # Two frequencies
    f0 = 50_000
    f1 = 150_000

    frequency = np.where(
        bits == 0,
        f0,
        f1
    )

    frequency = np.repeat(
        frequency,
        SAMPLES_PER_SYMBOL
    )

    phase = (
        2
        * np.pi
        * np.cumsum(frequency)
        / SAMPLE_RATE
    )

    iq = np.exp(
        1j * phase
    )

    return add_noise(iq)


# ==========================================================
# 16-QAM
# ==========================================================

def generate_16qam():

    levels = np.array(
        [-3, -1, 1, 3]
    )

    i = np.random.choice(
        levels,
        NUM_SYMBOLS
    )

    q = np.random.choice(
        levels,
        NUM_SYMBOLS
    )

    symbols = (
        i + 1j * q
    )

    symbols = (
        symbols
        / np.sqrt(
            np.mean(
                np.abs(symbols) ** 2
            )
        )
    )

    iq = np.repeat(
        symbols,
        SAMPLES_PER_SYMBOL
    )

    return add_noise(iq)


# ==========================================================
# SAVE IQ FILE
# ==========================================================

def save_iq(filename, iq):

    iq = np.asarray(
        iq,
        dtype=np.complex64
    )

    data = np.empty(
        len(iq) * 2,
        dtype=np.float32
    )

    data[0::2] = iq.real
    data[1::2] = iq.imag

    filepath = OUTPUT_DIR / filename

    data.tofile(filepath)

    print(
        f"Created: {filepath}"
    )

    print(
        f"  Samples: {len(iq):,}"
    )


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    np.random.seed(42)

    signals = {

        "test_bpsk.iq":
            generate_bpsk(),

        "test_qpsk.iq":
            generate_qpsk(),

        "test_8psk.iq":
            generate_8psk(),

        "test_2fsk.iq":
            generate_2fsk(),

        "test_16qam.iq":
            generate_16qam()
    }

    for filename, signal in signals.items():

        save_iq(
            filename,
            signal
        )

    print()
    print(
        "All test signals generated."
    )