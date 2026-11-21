"""The prediction baselines (task 6): simple rules, the old census, and the standard course methods.

Each entry of BASELINES is a fit_predict function for src.evaluate.run_model. Every model is fit on the
training rows only: scaling, tuning (on the inner split given by the harness) and fitting.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.data import EMB_ALL, EMB_MEAN, SEED, TARGET

# Fixed settings for the tree models. Tuning them inside 32 outer folds x 5 inner folds would multiply the
# run time by about ten; these are standard, conservative choices.
BOOSTING = dict(learning_rate=0.05, max_iter=500, early_stopping=False, random_state=SEED)
FOREST = dict(n_estimators=300, min_samples_leaf=5, max_features=0.33, n_jobs=-1, random_state=SEED)

RIDGE_ALPHAS = np.logspace(-2, 4, 7)      # on standardized features
LASSO_ALPHAS = np.logspace(-3, 0, 7)      # in index points, since the target is not rescaled


def sklearn_model(features, make_estimator, grid=None):
    """fit_predict for a scikit-learn estimator on `features`, tuned on the inner split when `grid` is given."""
    def fit_predict(train, test, cv, groups):
        model = make_estimator()
        info = {}
        if grid:
            search = GridSearchCV(model, grid, cv=list(cv.split(train, groups=groups)),
                                  scoring="neg_mean_squared_error")
            model = search.fit(train[features], train[TARGET]).best_estimator_
            info = {k.split("__")[-1]: float(v) for k, v in search.best_params_.items()}
        else:
            model.fit(train[features], train[TARGET])
        return model.predict(test[features]), info
    return fit_predict


def index_2010(train, test, cv, groups):
    """Line im_2020 ~ im10_aligned on training AGEBs with a 2010 value; NaN for AGEBs without one.

    Same rule as baseline_2010 in 03_pair_2010.ipynb, section 8. Used in notebook 04 to check the harness; the
    baseline of notebook 05 is census_2010, which also covers the AGEBs created after 2010.
    """
    fit_rows = train[train["has_2010"]]
    model = LinearRegression().fit(fit_rows[["im10_aligned"]], fit_rows[TARGET])
    pred = np.full(len(test), np.nan)
    has = test["has_2010"].to_numpy()
    pred[has] = model.predict(test.loc[has, ["im10_aligned"]])
    return pred, {"slope": model.coef_[0], "intercept": model.intercept_}


def lasso(train, test, cv, groups):
    """Lasso on the 128 embedding features, alpha tuned on the inner split.

    LassoCV follows the whole path of alphas with warm starts, about 20x faster than refitting each alpha.
    The scaler is fit once on all training rows (it uses no target, so the inner folds see no test data).
    """
    model = make_pipeline(StandardScaler(), LassoCV(alphas=LASSO_ALPHAS, cv=list(cv.split(train, groups=groups)),
                                                    max_iter=20_000))
    model.fit(train[EMB_ALL], train[TARGET])
    fitted = model[-1]
    return model.predict(test[EMB_ALL]), {"alpha": float(fitted.alpha_), "n_features": int((fitted.coef_ != 0).sum())}


def train_mean(train, test, cv, groups):
    """Predict the training mean everywhere. Not a baseline: a check of the harness (R2 close to 0)."""
    return np.full(len(test), train[TARGET].mean()), {}


log_density = FunctionTransformer(np.log1p)


def ridge_on(features):
    return sklearn_model(features, lambda: make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": RIDGE_ALPHAS})


def boosting_on(features):
    return sklearn_model(features, lambda: HistGradientBoostingRegressor(**BOOSTING))


CENSUS = ["census_2010"]   # own 2010 value, or the neighbors' for AGEBs created after 2010 (03_pair_2010.ipynb, 8.1)

# 1. No satellite data: where the AGEB is, how crowded it is, its municipality, the old census
NO_SATELLITE = {
    "coords": boosting_on(["lon", "lat"]),
    "density": sklearn_model(["pop_density"],
                             lambda: make_pipeline(log_density, HistGradientBoostingRegressor(**BOOSTING))),
    "municipal": sklearn_model(["imm_2020"], LinearRegression),
    "census_2010": sklearn_model(CENSUS, LinearRegression),
}

# 2. The course methods on the satellite embeddings
SATELLITE = {
    "ridge_mean64": ridge_on(EMB_MEAN),
    "ridge": ridge_on(EMB_ALL),
    "lasso": lasso,
    "rf": sklearn_model(EMB_ALL, lambda: RandomForestRegressor(**FOREST)),
    "boosting": boosting_on(EMB_ALL),
}

# 3. Satellite + the 2010 census, for the satellite models that were best in at least one split
#    (boosting: random, spatial, municipalities; ridge: held-out cities; see 05_baselines.ipynb, section 3)
SATELLITE_CENSUS = {
    "ridge_census": ridge_on(EMB_ALL + CENSUS),
    "boosting_census": boosting_on(EMB_ALL + CENSUS),
}

BASELINES = {**NO_SATELLITE, **SATELLITE, **SATELLITE_CENSUS}
