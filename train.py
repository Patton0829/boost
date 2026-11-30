"""Train histogram gradient boosting on downsampled time-frequency images."""

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from common import run_training


def train(dataset, epochs, seed, output):
    grid = dataset.pixels
    features = np.concatenate([
        grid.reshape(len(grid), -1),
        grid.mean(axis=1),
        grid.mean(axis=2),
    ], axis=1)
    model = HistGradientBoostingClassifier(
        loss="log_loss",
        max_iter=epochs,
        max_leaf_nodes=7,
        min_samples_leaf=10,
        max_bins=32,
        l2_regularization=0.2,
        early_stopping=False,
        random_state=seed,
    )
    training = dataset.training
    with threadpool_limits(limits=2):
        model.fit(features[training], dataset.truth[training])
        for probabilities in model.staged_predict_proba(features):
            output.log_probabilities(dataset, probabilities)
        joblib.dump(model, output.directory / "model.joblib", compress=3)
    return probabilities


if __name__ == "__main__":
    run_training("boost", 12, train)
