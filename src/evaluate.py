"""The shared evaluation harness: every model is run on the same frozen folds and scored the same way.

A model is a function

    fit_predict(train, test, cv, groups) -> (pred, info)

- train, test: rows of the modeling table (src.data.load_table) for one outer fold.
- cv, groups: the inner split to tune on, built from the training rows only (see inner_cv).
- pred: one prediction of im_2020 per test row (NaN allowed when the model cannot predict a row).
- info: a dict with anything worth keeping per fold (chosen hyperparameters, solver time, selected features), or {}.
"""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold

from src.data import IM_SD, RESULTS, SEED, SPLIT_COLS, TARGET

SPLITS = SPLIT_COLS

# ---- inner split for tuning: copied as is from 02_splits.ipynb, section 10 ----------------------
INNER_GROUP = {"fold_random": None, "fold_spatial": "block_id", "fold_mun": "cve_mun", "fold_city": "metro_id"}


def inner_cv(split_col, train_df, n_inner=5, seed=SEED):
    # (cv object, groups) to tune a model on train_df for the outer split `split_col`.
    group_col = INNER_GROUP[split_col]
    if group_col is None:
        return KFold(n_inner, shuffle=True, random_state=seed), None
    n = min(n_inner, train_df[group_col].nunique())
    if split_col == "fold_city":
        n = min(4, n)
    return GroupKFold(n_splits=n), train_df[group_col].to_numpy()


# ---- running a model ------------------------------------------------------------------------------
def _paths(name):
    return RESULTS / "predictions" / f"{name}.parquet", RESULTS / "fold_info" / f"{name}.csv"


def load_predictions(name):
    pred_path, info_path = _paths(name)
    return pd.read_parquet(pred_path), pd.read_csv(info_path)


def run_model(name, fit_predict, df, splits=SPLITS, overwrite=False, save=True, verbose=True):
    """Run fit_predict on every outer fold of every split. Returns (predictions, fold_info).

    With save=True the results go to results/predictions/<name>.parquet and results/fold_info/<name>.csv,
    and a later call only loads them (overwrite=True runs the model again).
    """
    pred_path, info_path = _paths(name)
    if save and not overwrite and pred_path.exists() and info_path.exists():
        if verbose:
            print(f"{name}: loaded from {pred_path.relative_to(RESULTS.parent)}")
        return load_predictions(name)

    rows, infos = [], []
    for split in splits:
        start = time.perf_counter()
        for fold in sorted(df[split].unique()):
            is_test = df[split].eq(fold).to_numpy()
            train, test = df[~is_test], df[is_test]
            assert not set(train["key"]) & set(test["key"]), "an AGEB is in both train and test"
            cv, groups = inner_cv(split, train)

            t0 = time.perf_counter()
            pred, info = fit_predict(train, test, cv, groups)
            seconds = time.perf_counter() - t0

            pred = np.asarray(pred, dtype=float)
            assert pred.shape == (len(test),), f"{name} returned {pred.shape} predictions for {len(test)} rows"
            rows.append(pd.DataFrame({"key": test["key"].to_numpy(), "split": split, "fold": int(fold),
                                      "y_pred": pred}))
            info = {k: (";".join(map(str, v)) if isinstance(v, (list, tuple)) else v) for k, v in info.items()}
            infos.append({"split": split, "fold": int(fold), "n_train": len(train), "n_test": len(test),
                          "seconds": round(seconds, 2), **info})
        if verbose:
            print(f"{name}: {split} done in {time.perf_counter() - start:.0f} s")

    preds = pd.concat(rows, ignore_index=True)
    fold_info = pd.DataFrame(infos)
    for split in splits:   # every AGEB is tested exactly once per split
        keys = preds.loc[preds["split"] == split, "key"]
        assert keys.is_unique and len(keys) == len(df), f"{split}: not one prediction per AGEB"

    if save:
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        info_path.parent.mkdir(parents=True, exist_ok=True)
        preds.to_parquet(pred_path, index=False)
        fold_info.to_csv(info_path, index=False)
    return preds, fold_info


# ---- scoring ----------------------------------------------------------------------------------------
SUBSETS = {
    None: lambda d: d,
    "has_2010": lambda d: d[d["has_2010"]],
    "new": lambda d: d[~d["has_2010"]],
}


def _joined(preds, df, subset):
    d = preds.merge(df[["key", TARGET, "metro_name", "has_2010", "match_type"]], on="key", validate="many_to_one")
    return SUBSETS[subset](d)


def _r2_mae(g):
    return r2_score(g[TARGET], g["y_pred"]), mean_absolute_error(g[TARGET], g["y_pred"])


def score(preds, df, subset=None):
    """One row per split: pooled R2 and MAE over all test predictions, plus spread and within-city R2.

    subset: None (all AGEBs), "has_2010" (AGEBs with a 2010 value) or "new" (AGEBs without one).
    AGEBs where the model returned NaN are not scored; share_scored says how many were.
    """
    d = _joined(preds, df, subset)
    out = []
    for split, g in d.groupby("split", sort=False):
        scored = g[g["y_pred"].notna()]
        r2, mae = _r2_mae(scored)
        fold_r2 = scored.groupby("fold").apply(lambda f: _r2_mae(f)[0] if len(f) > 1 else np.nan,
                                               include_groups=False)
        city_r2 = scored.groupby("metro_name").apply(lambda c: _r2_mae(c)[0], include_groups=False)
        out.append({"split": split, "R2": r2, "MAE": mae, "MAE_in_SD": mae / IM_SD,
                    "n_scored": len(scored), "share_scored": len(scored) / len(g),
                    "R2_fold_sd": fold_r2.std(), "R2_within_city_median": city_r2.median()})
    return pd.DataFrame(out).set_index("split")


def score_by_city(preds, df, split, subset=None):
    """R2 and MAE of each metro on its own, for one split."""
    d = _joined(preds, df, subset)
    d = d[(d["split"] == split) & d["y_pred"].notna()]
    rows = [{"metro_name": metro, "n": len(g), "R2": _r2_mae(g)[0], "MAE": _r2_mae(g)[1]}
            for metro, g in d.groupby("metro_name")]
    return pd.DataFrame(rows).set_index("metro_name").sort_values("R2")


def compare(names, df, metric="R2", subset=None):
    """Models (rows) x splits (columns) for one metric, read from the saved predictions."""
    table = {name: score(load_predictions(name)[0], df, subset)[metric] for name in names}
    return pd.DataFrame(table).T[SPLITS]
