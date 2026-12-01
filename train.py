"""Train histogram gradient boosting on downsampled time-frequency images."""

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from artifacts import publish_model
from common import run_training


IMAGE_SIZE = 12


def extract_features(grid):
    return np.concatenate([
        grid.reshape(len(grid), -1),
        grid.mean(axis=1),
        grid.mean(axis=2),
    ], axis=1)


def train(dataset, epochs, seed, output):
    features = extract_features(dataset.pixels)
    model = HistGradientBoostingClassifier(
        loss="log_loss",
        warm_start=True,
        max_leaf_nodes=7,
        min_samples_leaf=10,
        max_bins=32,
        l2_regularization=0.2,
        early_stopping=False,
        random_state=seed,
    )
    training = dataset.training
    fitted_features = features[training]
    fitted_labels = dataset.truth[training]
    with threadpool_limits(limits=2):
        for stage in range(1, epochs + 1):
            # Keep the existing trees and add a single boosting stage on the same data.
            model.set_params(max_iter=stage)
            model.fit(fitted_features, fitted_labels)
            probabilities = model.predict_proba(features)
            output.log_probabilities(dataset, probabilities)
        publish_model(output.artifact_root, "boost", dataset.classes, dataset.labels,
                      lambda path: joblib.dump(model, path, compress=3))
    return probabilities


if __name__ == "__main__":
    run_training("boost", IMAGE_SIZE, train)
