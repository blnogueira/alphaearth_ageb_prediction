"""Sparse regression (task 7): the best k embedding features, chosen by mixed-integer optimization.

For standardized features X (n x p) and centered target y, solve exactly (up to a time limit)

    min_beta  (1/n) ||y - X beta||^2 + lambda ||beta||^2     s.t.  at most k nonzero coefficients

with binary z_j (z_j = 0 forces beta_j = 0). By default this link is an indicator constraint, so no big-M bound is
needed; big_m switches to the classic big-M formulation (used in notebook 06 to compare the two). The objective only
depends on X'X / n and X'y / n, so the model has 2p variables whatever the number of AGEBs.
"""
from itertools import combinations

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, lasso_path
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import EMB_ALL, EMB_MEAN, RESULTS, SEED, SPLIT_COLS, TARGET
from src.evaluate import inner_cv
from src.models.baselines import BOOSTING, RIDGE_ALPHAS, sklearn_model

TIME_LIMIT = 60          # seconds per solve
STATUS = {GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time_limit", GRB.SUBOPTIMAL: "suboptimal"}


def _record_bounds(model, where):
    # Gurobi callback: keep (time, best solution found, proven lower bound) while branch and bound runs.
    # Gurobi calls it thousands of times per second, so a point is kept only every half second.
    if where == GRB.Callback.MIP:
        t = model.cbGet(GRB.Callback.RUNTIME)
        if not model._trace or t - model._trace[-1][0] >= 0.5:
            model._trace.append((t, model.cbGet(GRB.Callback.MIP_OBJBST), model.cbGet(GRB.Callback.MIP_OBJBND)))


def best_subset(X, y, k, lam, warm_start=None, time_limit=TIME_LIMIT, big_m=None, trace=False):
    """Exact best-subset ridge on standardized X and centered y. Returns (beta, solver info).

    big_m: None for indicator constraints; a number M for |beta_j| <= M z_j.
    trace: also return the upper and lower bounds over time in info["trace"].
    """
    n, p = X.shape
    Q = X.T @ X / n + lam * np.eye(p)
    c = X.T @ y / n

    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.TimeLimit = time_limit
    m.Params.Seed = SEED
    m.Params.MIPFocus = 3     # good solutions come fast (warm start); spend the time on the lower bound
    bound = GRB.INFINITY if big_m is None else big_m
    beta = m.addMVar(p, lb=-bound, ub=bound, name="beta")
    z = m.addMVar(p, vtype=GRB.BINARY, name="z")
    # constant y'y/n added so that the objective is the training MSE + penalty (and the gap is relative to it)
    m.setObjective(beta @ Q @ beta - 2 * c @ beta + float(y @ y) / n, GRB.MINIMIZE)
    m.addConstr(z.sum() <= k)
    if big_m is None:
        for j in range(p):
            m.addGenConstrIndicator(z[j].item(), False, beta[j].item() == 0.0)
    else:
        m.addConstr(beta <= big_m * z)
        m.addConstr(beta >= -big_m * z)
    if warm_start is not None:
        beta.Start = warm_start
        z.Start = (warm_start != 0).astype(float)
    m._trace = []
    m.optimize(_record_bounds if trace else None)

    info = {"status": STATUS.get(m.Status, str(m.Status)), "runtime": round(m.Runtime, 2),
            "mip_gap": m.MIPGap, "obj": m.ObjVal, "bound": m.ObjBound, "nodes": int(m.NodeCount)}
    if trace:
        info["trace"] = m._trace + [(m.Runtime, m.ObjVal, m.ObjBound)]
    b = beta.X.copy()
    b[z.X < 0.5] = 0.0
    return b, info


def _ridge_on(X, y, cols, alpha):
    """Ridge refit on a subset of columns, returned as a full-length coefficient vector."""
    b = np.zeros(X.shape[1])
    b[cols] = Ridge(alpha=alpha, fit_intercept=False).fit(X[:, cols], y).coef_
    return b


def _short(names):
    # emb_mean_A03 -> A03, emb_std_A03 -> sd_A03
    return [f.replace("emb_mean_", "").replace("emb_std_", "sd_") for f in names]


def _prepare(train, test, cv, groups, features):
    """Standardize on train, center y, and pick the ridge penalty on the inner split (same grid as the ridge baselines)."""
    scaler = StandardScaler().fit(train[features])
    X, X_test = scaler.transform(train[features]), scaler.transform(test[features])
    y_mean = train[TARGET].mean()
    y = train[TARGET].to_numpy() - y_mean
    search = GridSearchCV(Ridge(fit_intercept=False), {"alpha": RIDGE_ALPHAS},
                          cv=list(cv.split(train, groups=groups)), scoring="neg_mean_squared_error").fit(X, y)
    alpha = float(search.best_params_["alpha"])
    return X, X_test, y, y_mean, alpha, search.best_estimator_.coef_


def _warm_start(X, y, ridge_coef, k, alpha):
    """Ridge on all features, keep the k largest coefficients, refit ridge on those k: the obvious heuristic."""
    return _ridge_on(X, y, np.argsort(-np.abs(ridge_coef))[:k], alpha)


def _objective(X, y, beta, lam):
    return float(np.mean((y - X @ beta) ** 2) + lam * beta @ beta)


def sparse_model(k, features=EMB_MEAN, time_limit=TIME_LIMIT):
    """fit_predict: best k of `features`, with a ridge penalty tuned on the inner split.

    sklearn's Ridge minimizes ||y - Xb||^2 + alpha ||b||^2; dividing by n gives our objective with lambda = alpha / n.
    The solver starts from the warm start (_warm_start) and can only improve on it.
    """
    def fit_predict(train, test, cv, groups):
        X, X_test, y, y_mean, alpha, ridge_coef = _prepare(train, test, cv, groups, features)
        lam = alpha / len(y)
        warm = _warm_start(X, y, ridge_coef, k, alpha)
        beta, info = best_subset(X, y, k, lam, warm_start=warm, time_limit=time_limit)
        selected = [features[j] for j in np.flatnonzero(beta)]
        return X_test @ beta + y_mean, {"k": k, "alpha": alpha, "lambda": lam, **info,
                                        "warm_start_obj": _objective(X, y, warm, lam), "selected": _short(selected)}
    return fit_predict


def lasso_k(k, features=EMB_MEAN):
    """fit_predict for comparison: the features of the lasso path at the largest support of size <= k,
    then the same ridge refit on them. Same k and penalty as sparse_model, but the features come from a heuristic."""
    def fit_predict(train, test, cv, groups):
        X, X_test, y, y_mean, alpha, _ = _prepare(train, test, cv, groups, features)
        _, coefs, _ = lasso_path(X, y, alphas=200)
        sizes = (coefs != 0).sum(axis=0)
        best = np.flatnonzero(sizes <= k)[-1]        # path goes from large to small alpha: last one with <= k
        cols = np.flatnonzero(coefs[:, best])
        beta = _ridge_on(X, y, cols, alpha)
        return X_test @ beta + y_mean, {"k": k, "alpha": alpha, "n_selected": len(cols),
                                        "obj": _objective(X, y, beta, alpha / len(y)),
                                        "selected": _short([features[j] for j in cols])}
    return fit_predict


# ---- solver behavior on one fold, over time ---------------------------------------------------------------
TRACE_PATH = RESULTS / "fold_info" / "sparse_traces.csv"
MEANS, ALL = ("64 means", EMB_MEAN), ("128 features", EMB_ALL)
TRACE_RUNS = (
    # how the solver progresses for each k (indicator constraints, the formulation used everywhere)
    [{"features": f, "k": k, "m_factor": None} for f in (MEANS, ALL) for k in (5, 10, 20)]
    # indicator constraints against big-M, with a tight and a loose M
    + [{"features": MEANS, "k": k, "m_factor": m} for k in (10, 20) for m in (2, 5)]
)


def solver_traces(df, runs=TRACE_RUNS, split="fold_spatial", fold=0, overwrite=False):
    """Upper and lower bounds over time for a few solves on one outer fold, saved to results/fold_info.

    runs: dicts with "features" (name -> column list), "k", and "m_factor" (None for indicator constraints, or a
    big-M equal to m_factor times the largest warm-start coefficient). Returns one row per recorded point.
    """
    if TRACE_PATH.exists() and not overwrite:
        return pd.read_csv(TRACE_PATH)
    train = df[df[split] != fold]
    cv, groups = inner_cv(split, train)
    rows = []
    for run in runs:
        (fname, features), k, factor = run["features"], run["k"], run["m_factor"]
        X, _, y, _, alpha, ridge_coef = _prepare(train, train.iloc[:1], cv, groups, features)
        lam = alpha / len(y)
        warm = _warm_start(X, y, ridge_coef, k, alpha)
        big_m = None if factor is None else factor * np.abs(warm).max()
        _, info = best_subset(X, y, k, lam, warm_start=warm, big_m=big_m, trace=True)
        label = "indicator" if factor is None else f"big-M ({factor}x)"
        rows += [{"features": fname, "k": k, "formulation": label, "big_m": big_m, "time": t, "upper": ub,
                  "lower": lb, "status": info["status"], "warm_start_obj": _objective(X, y, warm, lam)}
                 for t, ub, lb in info["trace"]]
    out = pd.DataFrame(rows)
    out.to_csv(TRACE_PATH, index=False)
    return out


# ---- stability of the selected features ----------------------------------------------------------------
def selection_frequency(fold_info):
    """Share of outer folds in which each feature was selected, per split (features x splits)."""
    rows = [{"split": r.split, "feature": f} for r in fold_info.itertuples() for f in str(r.selected).split(";")]
    counts = pd.DataFrame(rows).groupby(["feature", "split"]).size().unstack(fill_value=0)
    return counts / fold_info.groupby("split").size()


def jaccard_between_folds(fold_info):
    """Average overlap |A ∩ B| / |A ∪ B| of the selected sets over all pairs of outer folds, per split."""
    out = {}
    for split, g in fold_info.groupby("split", sort=False):
        sets = [set(str(s).split(";")) for s in g["selected"]]
        out[split] = np.mean([len(a & b) / len(a | b) for a, b in combinations(sets, 2)])
    return pd.Series(out, name="jaccard")


# ---- why the sparse models fall short: diagnostics (notebook 06, section 11) -------------------------------
def _long(names):
    # A03 -> emb_mean_A03, sd_A03 -> emb_std_A03; other names (census_2010) unchanged
    return [f"emb_std_{s[3:]}" if s.startswith("sd_") else f"emb_mean_{s}" if s[:1] == "A" else s for s in names]


def _outer_fold(train, test):
    # (split, fold) of this outer fold: the split column in which the test rows share one fold absent from train
    for split in SPLIT_COLS:
        values = test[split].unique()
        if len(values) == 1 and values[0] not in set(train[split]):
            return split, int(values[0])
    raise ValueError("outer fold not found")


def pcr(r, extra=()):
    """Principal component regression: ridge on the first r principal components of the 128 embedding features.

    The components are fit on the training rows only (inside the pipeline) and chosen by variance, without looking
    at the target. `extra` columns (e.g. census_2010) enter the ridge as they are, next to the r components.
    """
    extra = list(extra)
    def make():
        pca = make_pipeline(StandardScaler(), PCA(r, random_state=SEED))
        if not extra:
            return make_pipeline(pca, Ridge())
        both = ColumnTransformer([("extra", StandardScaler(), extra), ("pca", pca, EMB_ALL)])
        return make_pipeline(both, Ridge())
    return sklearn_model(extra + EMB_ALL, make, {"ridge__alpha": RIDGE_ALPHAS})


def boosting_on_selected(source, random_control=False):
    """Boosting (same settings as notebook 05) on the features a sparse model selected in the same outer fold.

    source: name of a saved sparse model (e.g. "sparse128_k20"); its fold_info gives the selected set per fold.
    random_control: keep the non-embedding features of that set (the census) and replace the embedding features
    by as many drawn at random from the 128, with a fixed seed per fold.
    """
    selected = pd.read_csv(RESULTS / "fold_info" / f"{source}.csv").set_index(["split", "fold"])["selected"]

    def fit_predict(train, test, cv, groups):
        split, fold = _outer_fold(train, test)
        feats = _long(selected.loc[(split, fold)].split(";"))
        if random_control:
            extra = [f for f in feats if f not in EMB_ALL]
            rng = np.random.default_rng(SEED + fold + 100 * SPLIT_COLS.index(split))
            feats = extra + list(rng.choice(EMB_ALL, len(feats) - len(extra), replace=False))
        model = HistGradientBoostingRegressor(**BOOSTING).fit(train[feats], train[TARGET])
        return model.predict(test[feats]), {"selected": _short(feats)}
    return fit_predict
