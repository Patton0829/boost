"""Diagnose PNG test images using a saved boosting model."""

import joblib
from threadpoolctl import threadpool_limits

from artifacts import run_prediction
from common import load_validation
from train import IMAGE_SIZE, extract_features


def predict(model_path, pixels):
    model = joblib.load(model_path)
    with threadpool_limits(limits=2):
        return model.predict_proba(extract_features(pixels))


if __name__ == "__main__":
    run_prediction("boost", IMAGE_SIZE, predict, load_validation)
