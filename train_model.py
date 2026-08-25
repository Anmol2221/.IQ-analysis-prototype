import sys
from pathlib import Path

import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

sys.path.append(
    str(Path(__file__).parent / "src")
)

from features import extract_features


# ============================================================
# PARAMETERS
# ============================================================

SAMPLE_RATE = 1_000_000

SAMPLES_PER_SYMBOL = 8

NUM_SYMBOLS = 256

NUM_EXAMPLES_PER_CLASS = 300

RNG = np.random.default_rng(42)


# ============================================================
# COMMON
# ============================================================

def add_noise(signal, snr_db):
    """
    Add complex AWGN.
    """

    power = np.mean(
        np.abs(signal) ** 2
    )

    noise_power = power / (
        10 ** (snr_db / 10)
    )

    noise = np.sqrt(
        noise_power / 2
    ) * (
        RNG.standard_normal(
            len(signal)
        )
        +
        1j * RNG.standard_normal(
            len(signal)
        )
    )

    return signal + noise


def pulse_shape(symbols):
    """
    Simple rectangular pulse shaping.
    """

    return np.repeat(
        symbols,
        SAMPLES_PER_SYMBOL
    )


# ============================================================
# BPSK
# ============================================================

def generate_bpsk():

    bits = RNG.integers(
        0,
        2,
        NUM_SYMBOLS
    )

    symbols = (
        2 * bits - 1
    ).astype(np.float32)

    return pulse_shape(symbols).astype(
        np.complex64
    )


# ============================================================
# QPSK
# ============================================================

def generate_qpsk():

    symbols = RNG.integers(
        0,
        4,
        NUM_SYMBOLS
    )

    phases = (
        2 * np.pi * symbols / 4
        + np.pi / 4
    )

    constellation = np.exp(
        1j * phases
    )

    return pulse_shape(
        constellation
    ).astype(np.complex64)


# ============================================================
# 8-PSK
# ============================================================

def generate_8psk():

    symbols = RNG.integers(
        0,
        8,
        NUM_SYMBOLS
    )

    phases = (
        2 * np.pi * symbols / 8
    )

    constellation = np.exp(
        1j * phases
    )

    return pulse_shape(
        constellation
    ).astype(np.complex64)


# ============================================================
# 16-QAM
# ============================================================

def generate_16qam():

    levels = np.array([
        -3,
        -1,
        1,
        3
    ])

    i = RNG.choice(
        levels,
        NUM_SYMBOLS
    )

    q = RNG.choice(
        levels,
        NUM_SYMBOLS
    )

    constellation = (
        i + 1j * q
    )

    constellation /= np.sqrt(10)

    return pulse_shape(
        constellation
    ).astype(np.complex64)


# ============================================================
# 2-FSK
# ============================================================

def generate_2fsk():

    bits = RNG.integers(
        0,
        2,
        NUM_SYMBOLS
    )

    frequencies = np.where(
        bits == 0,
        -0.15,
        0.15
    )

    phase = np.zeros(
        NUM_SYMBOLS
    )

    current_phase = 0.0

    for i in range(NUM_SYMBOLS):

        phase[i] = current_phase

        current_phase += (
            2 * np.pi
            * frequencies[i]
        )

    symbols = np.exp(
        1j * phase
    )

    return pulse_shape(
        symbols
    ).astype(np.complex64)


# ============================================================
# GENERATOR
# ============================================================

GENERATORS = {
    "BPSK": generate_bpsk,
    "QPSK": generate_qpsk,
    "8PSK": generate_8psk,
    "2FSK": generate_2fsk,
    "16QAM": generate_16qam
}


# ============================================================
# DATASET
# ============================================================

def create_dataset():

    X = []
    y = []

    print("Generating training dataset...")

    for label, generator in GENERATORS.items():

        print(
            f"Generating {label}..."
        )

        for _ in range(
            NUM_EXAMPLES_PER_CLASS
        ):

            samples = generator()

            # Random SNR between 8 and 20 dB
            snr = RNG.uniform(
                8,
                20
            )

            samples = add_noise(
                samples,
                snr
            )

            features = extract_features(
                samples,
                SAMPLE_RATE
            )

            X.append(features)
            y.append(label)

    return np.asarray(X), np.asarray(y)


# ============================================================
# TRAIN
# ============================================================

def main():

    X, y = create_dataset()

    print(
        f"\nDataset shape: {X.shape}"
    )

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )

    print("\nTraining model...")

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    print("\nClassification report:\n")

    print(
        classification_report(
            y_test,
            predictions
        )
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    model_directory = (
        Path(__file__).parent
        / "models"
    )

    model_directory.mkdir(
        exist_ok=True
    )

    model_path = (
        model_directory
        / "modulation_classifier.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    print(
        f"\nModel saved to:\n{model_path}"
    )


if __name__ == "__main__":
    main()