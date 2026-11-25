"""Budget allocation from point predictions (tasks 10–13): which AGEBs to fund with a limited budget.

Every plan solves the same binary knapsack and only the index used to decide changes:

    max  sum_i P_i * need(IM_hat_i) * z_i     s.t.  sum_i (c0 + c1 * P_i) * z_i <= B,   z_i in {0, 1}

and every plan is scored with the TRUE 2020 index, using the same need function:  V(z) = sum_i P_i * need(IM_i) * z_i.
The oracle solves the same problem knowing the 2020 index.

Conventions (decided before running the final notebook):
- need: the gap below T = 118.609, CONAPO's boundary between Alto and Medio. Higher need = more marginalized.
- AGEBs with zero predicted need are not eligible (removed from the problem); the budget is a ceiling, and money
  that cannot buy another positive-value project stays unused.
- The knapsack is solved to proven optimality (MIPGap = 0), so results do not depend on where the solver stopped.
- Sensitivities: distance to U = 126 (the largest index predicted from the 2010 census alone), linear and squared.
"""
import numpy as np
import pandas as pd

from src.data import RESULTS

ALLOC_DIR = RESULTS / "allocation"

T = 118.609          # CONAPO 2020 boundary between Alto and Medio (urban AGEB index)
U = 126.0            # largest im_2020 predicted by census_2010 (any split), rounded: the "least marginalized" anchor
BUDGETS = (0.05, 0.10, 0.15)
C1 = 1.0             # cost per resident (hypothetical units)

NEEDS = {
    "gap": lambda x, u=U: np.maximum(0.0, T - np.asarray(x, float)),
    "linear": lambda x, u=U: np.maximum(0.0, u - np.asarray(x, float)),
    "quadratic": lambda x, u=U: np.maximum(0.0, u - np.asarray(x, float)) ** 2,
}


def cost(pop, c0):
    """c_i = c0 + c1 * P_i: a fixed part per project plus a part per resident."""
    return c0 + C1 * np.asarray(pop, float)


def solve_knapsack(value, c, budget, mip_gap=0.0, time_limit=60, spend_tiebreak=False, env=None):
    """Binary knapsack over the AGEBs with value > 0. Returns (z, info).

    spend_tiebreak (diagnostic only): among plans with the optimal predicted value, take one that spends the most.
    info: solver status, time, objective, bound and gap, so every result can be checked.
    """
    import gurobipy as gp

    value, c = np.asarray(value, float), np.asarray(c, float)
    idx = np.flatnonzero(value > 0)
    z_full = np.zeros(len(value))
    info = {"n_eligible": len(idx), "budget": budget}
    if len(idx) == 0:
        return z_full, {**info, "status": "no eligible AGEB", "runtime": 0.0, "obj": 0.0, "bound": 0.0, "gap": 0.0}
    if c[idx].sum() <= budget:          # everything eligible fits: no optimization needed
        z_full[idx] = 1
        return z_full, {**info, "status": "all eligible fit", "runtime": 0.0, "obj": value[idx].sum(),
                        "bound": value[idx].sum(), "gap": 0.0}

    m = gp.Model(env=env) if env is not None else gp.Model()
    m.Params.OutputFlag = 0
    m.Params.MIPGap = mip_gap
    m.Params.TimeLimit = time_limit
    m.Params.Seed = 0
    z = m.addMVar(len(idx), vtype=gp.GRB.BINARY)
    m.addConstr(c[idx] @ z <= budget)
    m.setObjective(value[idx] @ z, gp.GRB.MAXIMIZE)
    m.optimize()
    x = np.round(z.X)
    info.update(status="optimal" if m.Status == gp.GRB.OPTIMAL else f"status {m.Status}",
                runtime=m.Runtime, obj=m.ObjVal, bound=m.ObjBound,
                gap=abs(m.ObjBound - m.ObjVal) / max(abs(m.ObjVal), 1e-12))
    if spend_tiebreak:
        best = value[idx] @ x
        m.addConstr(value[idx] @ z >= best * (1 - 1e-9))
        m.setObjective(c[idx] @ z, gp.GRB.MAXIMIZE)
        z.Start = x
        m.optimize()
        x = np.round(z.X)
        info.update(runtime=info["runtime"] + m.Runtime, tiebreak_status=m.Status,
                    pred_value_change=(value[idx] @ x - best) / max(abs(best), 1e-12))
    z_full[idx] = x
    return z_full, info


def plan(need_hat, pop, c, share, scope="national", metro=None, env=None, **kw):
    """Solve one plan. share = s in B = s * sum(c). scope "metro": each metro gets s of its own cost.

    Returns (z, infos), infos = one dict per knapsack solved.
    """
    value = np.asarray(pop, float) * np.asarray(need_hat, float)
    if scope == "national":
        z, info = solve_knapsack(value, c, share * c.sum(), env=env, **kw)
        return z, [info]
    z, infos = np.zeros(len(value)), []
    for mt in np.unique(metro):
        idx = np.flatnonzero(metro == mt)
        zi, info = solve_knapsack(value[idx], c[idx], share * c[idx].sum(), env=env, **kw)
        z[idx] = zi
        infos.append({**info, "metro": mt})
    return z, infos


def load_or_run(name, compute, overwrite=False, save=True, verbose=True):
    """Same idea as run_model in src/evaluate.py: solve once, then load from results/allocation/.

    compute() -> (metrics, plans, solves), three DataFrames:
      metrics: one row per (split, plan) with the scores of evaluate();
      plans:   the funded AGEBs, columns key, split, plan;
      solves:  one row per knapsack (status, time, objective, bound, gap).
    Saved as results/allocation/<name>_{metrics.csv, plans.parquet, solves.csv}; overwrite=True solves again.
    """
    paths = {"metrics": ALLOC_DIR / f"{name}_metrics.csv", "plans": ALLOC_DIR / f"{name}_plans.parquet",
             "solves": ALLOC_DIR / f"{name}_solves.csv"}
    if save and not overwrite and all(p.exists() for p in paths.values()):
        if verbose:
            print(f"{name}: loaded from {ALLOC_DIR.name}/")
        return (pd.read_csv(paths["metrics"]), pd.read_parquet(paths["plans"]),
                pd.read_csv(paths["solves"]))
    metrics, plans, solves = compute()
    if save:
        ALLOC_DIR.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(paths["metrics"], index=False)
        plans.to_parquet(paths["plans"], index=False)
        solves.to_csv(paths["solves"], index=False)
    if verbose:
        print(f"{name}: solved{' and saved' if save else ''} ({solves['runtime'].sum():.0f} s of solver time)")
    return metrics, plans, solves


def evaluate(z, need_true, pop, c, budget, new, high):
    """Metrics of one plan, all with the TRUE 2020 need. new: AGEB created after 2010; high: Alto/Muy alto in 2020."""
    z, pop = np.asarray(z, float), np.asarray(pop, float)
    w = pop * need_true                                   # true weighted need of each AGEB
    out = {"value": (w * z).sum(),
           "budget_spent": 100 * (c * z).sum() / budget,
           "n_funded": int(z.sum()),
           "residents_funded_M": (pop * z).sum() / 1e6,
           "high_res_covered": 100 * (pop * high * z).sum() / (pop * high).sum()}
    for name, mask in [("new", new), ("old", ~new)]:
        out[f"value_{name}"] = (w * z)[mask].sum()
        out[f"need_covered_{name}"] = 100 * (w * z)[mask].sum() / w[mask].sum()   # share of the group's need funded
    return out


def need_breakdown(z, need_hat, need_true, pop):
    """Where the TRUE weighted need goes for one plan: funded, eligible but not funded (budget), or invisible
    (true need > 0 but predicted need = 0, so the plan can never fund it). Shares of the total true need, in %."""
    w = np.asarray(pop, float) * need_true
    funded = z > 0
    eligible = need_hat > 0
    return {"funded": 100 * w[funded].sum() / w.sum(),
            "eligible, not funded": 100 * w[eligible & ~funded].sum() / w.sum(),
            "invisible": 100 * w[~eligible].sum() / w.sum()}


def swaps(z_base, z_alt, need_true, pop, new, err_base, err_alt):
    """Compare two plans AGEB by AGEB: funded by both, only the alternative (enters), only the base (leaves), neither.

    value_alt - value_base = value(enters) - value(leaves), exactly. Also where the better prediction happened: the
    reduction in squared error (base minus alternative) in each group, as % of the total reduction. Positive = the
    alternative predicts better there; the shares add up to 100.
    """
    w = np.asarray(pop, float) * need_true
    group = np.select([(z_base > 0) & (z_alt > 0), (z_alt > 0) & (z_base == 0), (z_base > 0) & (z_alt == 0)],
                      ["both", "enters", "leaves"], "neither")
    d_sq = err_base ** 2 - err_alt ** 2
    rows = []
    for g in ["both", "enters", "leaves", "neither"]:
        for kind, mask in [("new", new), ("old", ~new)]:
            sel = (group == g) & mask
            rows.append({"group": g, "AGEB": kind, "n": int(sel.sum()), "true value": w[sel].sum(),
                         "error reduction (% of total)": 100 * d_sq[sel].sum() / d_sq.sum()})
    return pd.DataFrame(rows)
