"""Median and robust regression (task 8), plus Huber regression as a standard reference.

Both course models are linear in the standardized features, like ridge; they differ in what they minimize:

    median:  (1/n) sum_i |r_i|  +  alpha ||beta||_1
    robust:  min_beta  max_{|delta_ij| <= rho}  (1/n) sum_i (y_i - b0 - (x_i + delta_i) beta)^2
           = min_beta  (1/n) sum_i (|r_i| + rho ||beta||_1)^2

where r_i = y_i - b0 - x_i beta. In the robust model every feature of every AGEB may be off by up to rho standard
deviations, chosen in the worst way; the closed form of the inner max is the one in Bertsimas & Copenhaver (2018).

The exact problems are linear/conic programs. With ~14,000 AGEBs an exact LP takes about 90 s per fit (HiGHS), and the
harness needs hundreds of fits, so |.| is smoothed as sqrt(.^2 + eps^2) with eps = 0.1% of sd(y) and the problem is
solved with L-BFGS (well under a second). 07_median_robust.ipynb, section 2, checks this against the exact LP.
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import make_scorer, mean_pinball_loss
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import EMB_ALL, SEED, TARGET

CENSUS = ["census_2010"]
MEDIAN_ALPHAS = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1]     # lasso-type penalty, index points per coefficient unit
ROBUST_RHOS = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1]       # feature uncertainty, in SDs of each feature
HUBER_ALPHAS = [0.001, 0.1, 10.0]                        # ridge penalty of HuberRegressor


class _SmoothLinear(BaseEstimator, RegressorMixin):
    """Shared plumbing: standardize X on the training rows, find (b0, beta) with L-BFGS, predict."""

    def _prep(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.x_mean_, self.x_sd_ = X.mean(0), X.std(0) + 1e-12
        return (X - self.x_mean_) / self.x_sd_, y

    def _solve(self, fun, w0):
        res = minimize(fun, w0, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter, "gtol": 1e-6})
        self.n_iter_, self.converged_ = int(res.nit), bool(res.success)
        return res.x

    def predict(self, X):
        return self.intercept_ + ((np.asarray(X, float) - self.x_mean_) / self.x_sd_) @ self.coef_

    @staticmethod
    def _start(Z, y, center):
        return np.concatenate([[center], np.linalg.lstsq(Z, y - y.mean(), rcond=None)[0]])


class MedianRegression(_SmoothLinear):
    def __init__(self, alpha=0.0, eps=1e-3, max_iter=3000):
        self.alpha, self.eps, self.max_iter = alpha, eps, max_iter

    def fit(self, X, y):
        Z, y = self._prep(X, y)
        n, e = len(y), self.eps * np.std(y)

        def fun(w):
            b0, b = w[0], w[1:]
            r = y - b0 - Z @ b
            s, sb = np.sqrt(r**2 + e**2), np.sqrt(b**2 + e**2)
            f = s.sum() / n + self.alpha * sb.sum()
            g = np.concatenate([[-(r / s).sum() / n], -Z.T @ (r / s) / n + self.alpha * b / sb])
            return f, g

        w = self._solve(fun, self._start(Z, y, np.median(y)))
        self.intercept_, self.coef_ = w[0], w[1:]
        return self


class RobustRegression(_SmoothLinear):
    """unprotected: number of LAST columns assumed exact (e.g. 1 for census_2010 after the 128 satellite features);
    only the other columns may be perturbed by up to rho, so only their weights enter the worst case."""

    def __init__(self, rho=0.0, unprotected=0, eps=1e-3, max_iter=3000):
        self.rho, self.unprotected, self.eps, self.max_iter = rho, unprotected, eps, max_iter

    def fit(self, X, y):
        Z, y = self._prep(X, y)
        n, e = len(y), self.eps * np.std(y)
        mask = np.ones(Z.shape[1])
        if self.unprotected:
            mask[-self.unprotected:] = 0.0

        def fun(w):
            b0, b = w[0], w[1:]
            r = y - b0 - Z @ b
            s, sb = np.sqrt(r**2 + e**2), np.sqrt(b**2 + e**2)
            m = s + self.rho * (mask * sb).sum()          # worst-case absolute error of each AGEB
            t = 2 * m / n
            g = np.concatenate([[-(t * r / s).sum()], -Z.T @ (t * r / s) + t.sum() * self.rho * mask * b / sb])
            return (m**2).sum() / n, g

        w = self._solve(fun, self._start(Z, y, y.mean()))
        self.intercept_, self.coef_ = w[0], w[1:]
        return self


class QuantileRegression(_SmoothLinear):
    """Linear quantile regression: predicts the tau-quantile of im_2020 for AGEBs that look alike.

        min  (1/n) sum_i pinball_tau(r_i)  +  alpha ||beta||_1,   pinball_tau(r) = tau r if r >= 0, (tau - 1) r if r < 0

    tau = 0.5 is median regression (with half the loss of MedianRegression). tau < 0.5 is pessimistic: under-predicting
    (r > 0) costs tau, over-predicting costs 1 - tau, so the model leans toward worse conditions. pinball_tau(r) =
    0.5 |r| + (tau - 0.5) r, with |r| smoothed as in MedianRegression.
    """

    def __init__(self, tau=0.5, alpha=0.0, eps=1e-3, max_iter=3000):
        self.tau, self.alpha, self.eps, self.max_iter = tau, alpha, eps, max_iter

    def fit(self, X, y):
        Z, y = self._prep(X, y)
        n, e = len(y), self.eps * np.std(y)

        def fun(w):
            b0, b = w[0], w[1:]
            r = y - b0 - Z @ b
            s, sb = np.sqrt(r**2 + e**2), np.sqrt(b**2 + e**2)
            f = (0.5 * s + (self.tau - 0.5) * r).sum() / n + self.alpha * sb.sum()
            dr = 0.5 * r / s + (self.tau - 0.5)          # d loss / d r
            g = np.concatenate([[-dr.sum() / n], -Z.T @ dr / n + self.alpha * b / sb])
            return f, g

        w = self._solve(fun, self._start(Z, y, np.quantile(y, self.tau)))
        self.intercept_, self.coef_ = w[0], w[1:]
        return self


def _tuned(features, estimator, grid, scoring):
    """fit_predict for src.evaluate.run_model: tune `grid` on the inner split, refit on all training rows."""
    def fit_predict(train, test, cv, groups):
        search = GridSearchCV(estimator, grid, cv=list(cv.split(train, groups=groups)), scoring=scoring, n_jobs=-1)
        search.fit(train[features], train[TARGET])
        model = search.best_estimator_
        info = {k.split("__")[-1]: float(v) for k, v in search.best_params_.items()}
        last = model[-1] if hasattr(model, "steps") else model
        coef = getattr(last, "coef_", None)
        if coef is not None:
            info["n_nonzero"] = int((np.abs(coef) > 1e-6).sum())
        if hasattr(last, "converged_"):
            info["converged"] = last.converged_
        return model.predict(test[features]), info
    return fit_predict


def median_on(features, alphas=MEDIAN_ALPHAS):
    # tuned on mean absolute error: the loss the model itself minimizes
    return _tuned(features, MedianRegression(), {"alpha": alphas}, "neg_mean_absolute_error")


def robust_on(features, rhos=ROBUST_RHOS):
    return _tuned(features, RobustRegression(), {"rho": rhos}, "neg_mean_squared_error")


def huber_on(features, alphas=HUBER_ALPHAS):
    return _tuned(features, make_pipeline(StandardScaler(), HuberRegressor(max_iter=1000)),
                  {"huberregressor__alpha": alphas}, "neg_mean_absolute_error")


def fixed(estimator, features):
    """fit_predict without tuning (for the price-of-robustness curve)."""
    def fit_predict(train, test, cv, groups):
        model = clone(estimator).fit(train[features], train[TARGET])
        return model.predict(test[features]), {}
    return fit_predict


def with_noise(fit_predict, features, level, seed=SEED):
    """Wrap any fit_predict so that the TEST features get normal noise of `level` x (training SD of each feature).

    The model is fit on clean training data, as usual; only what it is asked to predict is perturbed. This imitates
    using embeddings from another year or season than those the model was trained on.
    """
    def noisy_fit_predict(train, test, cv, groups):
        rng = np.random.default_rng([seed, len(train), len(test)])     # same noise for every model on a fold
        sd = train[features].std().to_numpy()
        test = test.copy()
        test[features] = test[features].to_numpy() + rng.normal(size=(len(test), len(features))) * sd * level
        return fit_predict(train, test, cv, groups)
    return noisy_fit_predict


def quantile_on(features, tau, alphas=MEDIAN_ALPHAS):
    # tuned on the pinball loss at the same tau: the loss the model itself minimizes
    scorer = make_scorer(mean_pinball_loss, alpha=tau, greater_is_better=False)
    return _tuned(features, QuantileRegression(tau=tau), {"alpha": alphas}, scorer)


# ---- tuning for noise: choose the setting on NOISY validation data ------------------------------------------
NOISE_TUNE = 0.25        # noise assumed at prediction time, in SDs of each satellite feature


def tuned_for_noise(features, make_model, grid, noisy=EMB_ALL, level=NOISE_TUNE, seed=SEED):
    """fit_predict that picks the setting whose model does best when the inner VALIDATION rows get noise of `level` SDs
    on the `noisy` columns (the satellite features), then refits on all training rows. Training rows stay clean.

    make_model(value) -> estimator; grid: list of values. Tuning on clean validation (as GridSearchCV does) picks
    almost no protection, because protection only pays off when the data is noisy.
    """
    cols = [features.index(c) for c in noisy if c in features]

    def fit_predict(train, test, cv, groups):
        X, y = train[features].to_numpy(float), train[TARGET].to_numpy(float)
        rng = np.random.default_rng([seed, len(train)])
        sd = X[:, cols].std(0)
        losses = {v: [] for v in grid}
        for tr, va in cv.split(X, groups=groups):
            Xva = X[va].copy()
            Xva[:, cols] += rng.normal(size=(len(va), len(cols))) * sd * level
            for v in grid:
                model = make_model(v).fit(X[tr], y[tr])
                losses[v].append(np.mean((y[va] - model.predict(Xva)) ** 2))
        best = min(grid, key=lambda v: np.mean(losses[v]))
        model = make_model(best).fit(X, y)
        return model.predict(test[features].to_numpy(float)), {"setting": float(best)}
    return fit_predict


def robust_for_noise(features, rhos=ROBUST_RHOS + [0.3]):
    unprotected = len([c for c in features if c not in EMB_ALL])     # e.g. census_2010: assumed exact
    return tuned_for_noise(features, lambda rho: RobustRegression(rho=rho, unprotected=unprotected), rhos)


def ridge_for_noise(features, alphas=tuple(np.logspace(-2, 5, 8))):
    # same tuning-for-noise rule for ridge, so the comparison is fair (ridge's penalty also protects against noise)
    return tuned_for_noise(features, lambda a: make_pipeline(StandardScaler(), Ridge(alpha=a)), list(alphas))


SATELLITE = {
    "median": median_on(EMB_ALL),
    "robust": robust_on(EMB_ALL),
    "huber": huber_on(EMB_ALL),
}
SATELLITE_CENSUS = {
    "median_census": median_on(EMB_ALL + CENSUS),
    "robust_census": robust_on(EMB_ALL + CENSUS),
    "huber_census": huber_on(EMB_ALL + CENSUS),
}
MODELS = {**SATELLITE, **SATELLITE_CENSUS}

# ---- improvements (notebook 07, section 8) ---------------------------------------------------------------------
PESSIMISTIC = {
    "quantile40": quantile_on(EMB_ALL, 0.40),
    "quantile25": quantile_on(EMB_ALL, 0.25),
    "quantile25_census": quantile_on(EMB_ALL + CENSUS, 0.25),
}
FOR_NOISE = {
    "ridge_noisetuned": ridge_for_noise(EMB_ALL),
    "robust_noisetuned": robust_for_noise(EMB_ALL),
    "ridge_census_noisetuned": ridge_for_noise(EMB_ALL + CENSUS),
    "robust_census_noisetuned": robust_for_noise(EMB_ALL + CENSUS),
}
