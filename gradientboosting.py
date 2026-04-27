import copy
from typing import Callable, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.tree import DecisionTreeRegressor

from goldenSectionSearch import GoldenSectionSearch


class MyGradientBoostingRegressor:
    def __init__(
        self,
        estimator: Callable[[ArrayLike], ArrayLike] = DecisionTreeRegressor(
            max_depth=2
        ),
        loss: Literal[
            "absolute_error", "squared_error", "squared_half", "huber"
        ] = "squared_error",  # 'exponential' podobno zle dziala dla gbm
        delta: float = 1.0,
        n_estimators: int = 50,
        learning_rate: float = 0.1,
        epsilon: float = 1e-10,
    ):
        self.n_estimators_ = n_estimators
        self.learning_rate_ = learning_rate
        self.estimator_ = estimator
        self.estimators_ = []
        self.f0_ = None
        self.delta_ = delta
        self.gammas_ = []
        self.epsilon_ = epsilon

        if loss == "absolute_error":
            self.loss_fn = lambda y, y_pred: np.abs(y - y_pred)
            self.pseudo_residuals_fn = lambda y, y_pred: np.sign(y - y_pred)

        elif loss == "squared_error":
            self.loss_fn = lambda y, y_pred: (y - y_pred) ** 2
            self.pseudo_residuals_fn = lambda y, y_pred: 2 * (y - y_pred)

        elif loss == "squared_half":
            self.loss_fn = lambda y, y_pred: 0.5 * (y - y_pred) ** 2
            self.pseudo_residuals_fn = lambda y, y_pred: y - y_pred

        elif loss == "huber":
            delta = self.delta_

            def huber_loss(y, y_pred):
                r = y - y_pred
                abs_r = np.abs(r)
                return np.where(
                    abs_r <= delta, 0.5 * r**2, delta * (abs_r - 0.5 * delta)
                )

            def huber_pseudo_residuals(y, y_pred):
                r = y - y_pred
                return np.where(np.abs(r) <= delta, r, delta * np.sign(r))

            self.loss_fn = huber_loss
            self.pseudo_residuals_fn = huber_pseudo_residuals

        else:
            raise ValueError("Invalid loss function")

    def fit(self, X: ArrayLike, y: ArrayLike):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()

        self.estimators_ = []
        self.gammas_ = []
        self.f0_ = None

        self.f0_ = GoldenSectionSearch(
            lambda c: np.sum(self.loss_fn(y, c)),
            alpha_min=np.min(y),
            alpha_max=np.max(y),
        )
        y_pred = np.ones_like(y, dtype=float) * self.f0_

        for m in range(self.n_estimators_):
            y_pred_prev = y_pred.copy()
            pseudo_resid = self.pseudo_residuals_fn(y, y_pred_prev)
            estimator = copy.deepcopy(self.estimator_)
            estimator.fit(X, pseudo_resid)
            h_pred = estimator.predict(X)

            alpha_max = np.max(np.abs(y - y_pred_prev)) / (
                np.max(np.abs(h_pred)) + self.epsilon_
            )

            if alpha_max <= self.epsilon_:
                break

            gamma_m = GoldenSectionSearch(
                lambda gamma: np.sum(self.loss_fn(y, y_pred_prev + gamma * h_pred)),
                alpha_min=-alpha_max,
                alpha_max=alpha_max,
            )
            gamma_m *= self.learning_rate_
            self.gammas_.append(gamma_m)
            self.estimators_.append(estimator)

            y_pred += gamma_m * h_pred

        return self

    def predict(self, X: ArrayLike):
        if self.f0_ is None:
            raise ValueError("Model has not been fitted yet.")

        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        y_pred = np.full(X.shape[0], self.f0_, dtype=float)

        for estimator, gamma in zip(self.estimators_, self.gammas_):
            y_pred += gamma * estimator.predict(X)

        return y_pred
