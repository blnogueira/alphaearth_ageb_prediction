"""Stable regression (task 9), after Bertsimas & Paskov (2020).

Instead of a random training set, fit the model that does well on the HARDEST subset of k = k_frac * n training AGEBs:

    min_beta  max_{|S| = k}  sum_{i in S} r_i^2  +  lam ||beta||^2
  = min_{beta, theta}  k * theta  +  sum_i (r_i^2 - theta)_+  +  lam ||beta||^2

(for a fixed beta the worst S is simply its k largest errors; theta is the threshold above which an AGEB is in it).
k_frac = 1 is exactly ridge. Features and label are standardized inside the model, so lam is on the scale of
scikit-learn's Ridge(alpha) on a standardized label. (.)_+ is smoothed with a softplus of temperature tau and the
problem is solved with L-BFGS; 08_stable.ipynb, section 2, checks that the result is the exact optimum.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import GridSearchCV

from src.data import EMB_ALL, TARGET

CENSUS = ["census_2010"]
K_FRACS = [0.5, 0.7, 0.9]
LAMS = [0.1, 1.0, 10.0, 100.0, 1000.0]


class StableRegression(BaseEstimator, RegressorMixin):
    def __init__(self, k_frac=0.7, lam=1.0, tau=1e-3, max_iter=3000):
        self.k_frac, self.lam, self.tau, self.max_iter = k_frac, lam, tau, max_iter

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.x_mean_, self.x_sd_ = X.mean(0), X.std(0) + 1e-12
        Z = (X - self.x_mean_) / self.x_sd_
        n, p = Z.shape
        k = int(round(self.k_frac * n))
        y_mean, y_sd = y.mean(), y.std()
        u = (y - y_mean) / y_sd

        def fun(w):
            b0, b, th = w[0], w[1:-1], w[-1]
            r = u - b0 - Z @ b
            z = (r**2 - th) / self.tau
            soft, weight = self.tau * np.logaddexp(0, z), expit(z)       # smoothed (.)_+ and its derivative
            f = k * th + soft.sum() + self.lam * (b @ b)
            g = np.concatenate([[-(2 * weight * r).sum()], -Z.T @ (2 * weight * r) + 2 * self.lam * b,
                                [k - weight.sum()]])
            return f / n, g / n

        b = np.linalg.solve(Z.T @ Z + self.lam * np.eye(p), Z.T @ u)      # start from ridge
        r2 = (u - Z @ b) ** 2
        theta0 = np.sort(r2)[::-1][k - 1] if k < n else 0.0
        res = minimize(fun, np.concatenate([[0.0], b, [theta0]]), jac=True, method="L-BFGS-B",
                       options={"maxiter": self.max_iter, "gtol": 1e-6})
        w = res.x
        self.n_iter_, self.converged_ = int(res.nit), bool(res.success)
        self.intercept_, self.coef_, self.theta_ = y_mean + y_sd * w[0], y_sd * w[1:-1], w[-1]
        r2 = (u - w[0] - Z @ w[1:-1]) ** 2
        self.hardest_ = r2 >= np.sort(r2)[::-1][k - 1]                     # the k hardest training AGEBs
        return self

    def predict(self, X):
        return self.intercept_ + ((np.asarray(X, float) - self.x_mean_) / self.x_sd_) @ self.coef_


def stable_on(features, k_fracs=K_FRACS, lams=LAMS):
    """fit_predict for src.evaluate.run_model: (k_frac, lam) tuned on the inner split."""
    def fit_predict(train, test, cv, groups):
        search = GridSearchCV(StableRegression(), {"k_frac": k_fracs, "lam": lams},
                              cv=list(cv.split(train, groups=groups)), scoring="neg_mean_squared_error", n_jobs=-1)
        model = search.fit(train[features], train[TARGET]).best_estimator_
        return model.predict(test[features]), {"k_frac": model.k_frac, "lam": model.lam,
                                               "converged": model.converged_}
    return fit_predict


def stable_fixed(features, k_frac, lam):
    """fit_predict with fixed settings (for the k_frac path)."""
    def fit_predict(train, test, cv, groups):
        model = StableRegression(k_frac=k_frac, lam=lam).fit(train[features], train[TARGET])
        return model.predict(test[features]), {}
    return fit_predict


MODELS = {
    "stable": stable_on(EMB_ALL),
    "stable_census": stable_on(EMB_ALL + CENSUS),
}
