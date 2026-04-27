from sklearn.tree import DecisionTreeRegressor
from typing import Literal, Callable
from numpy.typing import ArrayLike
import numpy as np
import copy
import pandas as pd


class MyAdaBoostRegressor:
    """
    https://www.researchgate.net/publication/2424244_Improving_Regressors_Using_Boosting_Techniques
    """

    def __init__(
        self,
        estimator: Callable[[ArrayLike], ArrayLike] = DecisionTreeRegressor(
            max_depth=2
        ),
        loss: Literal["linear", "square", "exponential"] = "linear",
        n_estimators: int = 50,
        learning_rate: float = 1.0,
        epsilon: float = 1e-10,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.estimator = estimator
        self.estimators = []
        self.estimator_weights = []

        if loss == "linear":
            self.calculate_loss = lambda abs_res: abs_res
        elif loss == "square":
            self.calculate_loss = lambda abs_res: abs_res**2
        elif loss == "exponential":
            self.calculate_loss = lambda abs_res: 1 - np.exp(-abs_res)
        else:
            raise ValueError("Invalid loss function")

        self.epsilon = epsilon

    def fit(self, X: ArrayLike, y: ArrayLike):
        n_samples = X.shape[0]
        weights = np.ones(n_samples) / n_samples
        self.estimators = []
        self.betas = []

        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if isinstance(y, pd.Series):
            y = y.to_numpy()

        for k in range(self.n_estimators):
            estimator = copy.deepcopy(self.estimator)
            X_sample, y_sample = self.get_boootstrap_sample(X, y, weights)
            estimator.fit(X_sample, y_sample, sample_weight=weights)
            predictions = estimator.predict(X)

            loss_value = np.abs(y - predictions)
            max_loss = loss_value.max()

            if max_loss <= self.epsilon:
                break

            loss_value = loss_value / max_loss
            loss_value = self.calculate_loss(loss_value)

            average_loss = np.average(loss_value, weights=weights)

            beta = average_loss / (1 - average_loss)

            self.estimators.append(estimator)
            self.betas.append(beta)

            weights = weights * (beta ** ((1 - loss_value) * self.learning_rate))
            weights = weights / np.sum(weights)

        self.estimator_weights = np.log(1 / np.array(self.betas))

    def predict(self, X: ArrayLike):
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()

        predictions = np.array([estimator.predict(X) for estimator in self.estimators])

        return np.array(
            [
                self.get_weighted_quantile(predictions[:, j], self.estimator_weights)
                for j in range(X.shape[0])
            ]
        )

    @staticmethod
    def get_weighted_quantile(values: ArrayLike, weights: ArrayLike, q: float = 0.5):
        sorted_idx = np.argsort(values)
        values = values[sorted_idx]
        weights = weights[sorted_idx]

        weights = weights / np.sum(weights)

        cumulative = np.cumsum(weights)

        return values[np.searchsorted(cumulative, q)]

    @staticmethod
    def get_boootstrap_sample(X: ArrayLike, y: ArrayLike, weights: ArrayLike):
        n_samples = X.shape[0]
        indices = np.random.choice(n_samples, size=n_samples, replace=True, p=weights)
        return X[indices], y[indices]
