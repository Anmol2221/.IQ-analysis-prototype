from pathlib import Path

import joblib
import numpy as np

from features import extract_features


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "modulation_classifier.joblib"
)


class ModulationClassifier:

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Model not found.\n"
                "Run train_model.py first."
            )

        self.model = joblib.load(
            MODEL_PATH
        )

    def predict(
        self,
        samples,
        sample_rate
    ):

        features = extract_features(
            samples,
            sample_rate
        )

        features = features.reshape(
            1,
            -1
        )

        prediction = self.model.predict(
            features
        )[0]

        probabilities = self.model.predict_proba(
            features
        )[0]

        confidence = float(
            np.max(probabilities)
        )

        return prediction, confidence