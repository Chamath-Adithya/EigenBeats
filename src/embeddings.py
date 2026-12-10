"""Fit compact baseline embeddings on reference features only."""
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from scipy.special import expit
import numpy as np

METHODS = ("scaled", "pca", "autoencoder")


class Embedder:
    def __init__(self, method, dimensions=16, seed=42):
        if method not in METHODS or dimensions < 1:
            raise ValueError("Choose a supported method and positive dimension")
        self.method = method
        self.dimensions = dimensions
        self.seed = seed
        self.scaler = StandardScaler()
        self.model = None

    def fit(self, features):
        scaled = self.scaler.fit_transform(features)
        width = min(self.dimensions, scaled.shape[1], len(scaled) - 1)
        if width < 1 or not np.any(scaled):
            raise ValueError("Fit requires at least two differing feature vectors")
        if self.method == "pca":
            self.model = PCA(n_components=width, svd_solver="full").fit(scaled)
        elif self.method == "autoencoder":
            self.model = MLPRegressor(
                hidden_layer_sizes=(width,), activation="logistic",
                random_state=self.seed, max_iter=800, tol=0.0001,
            ).fit(scaled, scaled)
        return self

    def transform(self, features):
        scaled = self.scaler.transform(features)
        if self.method == "pca":
            return self.model.transform(scaled)
        if self.method == "autoencoder":
            logits = scaled @ self.model.coefs_[0] + self.model.intercepts_[0]
            return expit(logits) - 0.5
        return scaled
