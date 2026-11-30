"""Nonlinear fits for the protein-density, waste-multiplier and loss models.

The saturating curve is pooled nonlinear least squares with a Mundlak term.
Country-clustered sandwich standard errors use the Gauss-Newton Jacobian.
Kappa is not estimated in that regression. It is chosen on a hold-out grid.
"""

from __future__ import annotations

from math import erfc, inf, log, sqrt
from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares, minimize

HALVES = (0, 5, 10, 25, 50, 100, inf)


class SaturatingFit(NamedTuple):
    level0: float
    level_inf: float
    y_h: float
    gamma: float
    delta: float
    se: tuple[float, float, float, float, float]
    sse: float
    n: int
    countries: int
    success: bool
    kind: str
    p_delta: float


class KappaChoice(NamedTuple):
    half_life: float
    assumed: bool
    rmse: float
    table: tuple[tuple[float, float, float, int], ...]


def normal_p(z: float) -> float:
    """Two-sided p-value from a standard normal statistic."""
    return erfc(abs(z) / sqrt(2))


def _index(country: np.ndarray) -> np.ndarray:
    _, inv = np.unique(country, return_inverse=True)
    return inv


def demean(values: np.ndarray, country: np.ndarray) -> np.ndarray:
    values = np.asarray(values, float)
    inv = _index(country)
    counts = np.bincount(inv)
    means = np.bincount(inv, weights=values) / counts
    return values - means[inv]


def mundlak(log_y: np.ndarray, country: np.ndarray) -> np.ndarray:
    """Country mean of log Y, centred on the sample mean of log Y."""
    log_y = np.asarray(log_y, float)
    inv = _index(country)
    counts = np.bincount(inv)
    means = np.bincount(inv, weights=log_y) / counts
    return means[inv] - log_y.mean()


def cluster_cov(jac: np.ndarray, resid: np.ndarray, country: np.ndarray) -> np.ndarray:
    """Cluster-robust covariance of a nonlinear least-squares parameter."""
    jac = np.asarray(jac, float)
    resid = np.asarray(resid, float)
    n, k = jac.shape
    gram = jac.T @ jac
    if n <= k or np.linalg.matrix_rank(gram) < k:
        return np.full((k, k), np.nan)
    bread = np.linalg.inv(gram)
    meat = np.zeros((k, k))
    inv = _index(country)
    for group in range(int(inv.max()) + 1):
        keep = inv == group
        score = jac[keep].T @ resid[keep]
        meat += np.outer(score, score)
    g = int(inv.max()) + 1
    scale = g / (g - 1) * (n - 1) / (n - k) if g > 1 else 1.0
    return scale * bread @ meat @ bread


def _logit(p: float) -> float:
    p = min(max(p, 1e-8), 1 - 1e-8)
    return log(p / (1 - p))


def _unpack(theta: np.ndarray, upper: float | None) -> tuple[float, float, float, float, float]:
    a, b, c, d, delta = (float(v) for v in theta)
    if upper is None:
        level0 = float(np.exp(a))
        level_inf = level0 + float(np.exp(b))
    else:
        level0 = upper / (1.0 + float(np.exp(-a)))
        level_inf = level0 + (upper - level0) / (1.0 + float(np.exp(-b)))
    return level0, level_inf, float(np.exp(c)), float(np.exp(d)), delta


def pack(level0: float, level_inf: float, y_h: float, gamma: float, delta: float, upper: float | None) -> np.ndarray:
    if upper is None:
        a = log(level0)
        b = log(level_inf - level0)
    else:
        a = _logit(level0 / upper)
        b = _logit((level_inf - level0) / (upper - level0))
    return np.array([a, b, log(y_h), log(gamma), delta], float)


def star(income, level0: float, level_inf: float, y_h: float, gamma: float) -> np.ndarray:
    """level0 + (level_inf - level0) / (1 + (y_h / Y)^gamma), stable in logs."""
    income = np.asarray(income, float)
    log_ratio = np.clip(gamma * (log(y_h) - np.log(income)), -60, 60)
    return level0 + (level_inf - level0) / (1.0 + np.exp(log_ratio))


def _scientific_se(theta: np.ndarray, cov: np.ndarray, upper: float | None) -> np.ndarray:
    base = np.array(_unpack(theta, upper))
    grads = []
    for i in range(theta.size):
        step = np.array(theta, float)
        step[i] += 1e-6
        grads.append((np.array(_unpack(step, upper)) - base) / 1e-6)
    jacobian = np.column_stack(grads)
    var = np.diag(jacobian @ cov @ jacobian.T)
    return np.sqrt(np.maximum(var, 0.0))


def fit_saturating(
    income: np.ndarray,
    outcome: np.ndarray,
    country: np.ndarray,
    upper: float | None,
    starts: list[tuple[float, float, float, float, float]],
    compute_se: bool = True,
) -> SaturatingFit:
    """Pooled NLS of the saturating curve plus a Mundlak term in log income."""
    income = np.asarray(income, float)
    outcome = np.asarray(outcome, float)
    country = np.asarray(country)
    if income.size < 8:
        raise ValueError(f"saturating fit needs more than {income.size} rows")
    centred = mundlak(np.log(income), country)

    def residual(theta: np.ndarray) -> np.ndarray:
        level0, level_inf, y_h, gamma, delta = _unpack(theta, upper)
        return outcome - star(income, level0, level_inf, y_h, gamma) - delta * centred

    best = None
    for start in starts:
        result = least_squares(residual, pack(*start, upper), method="lm", xtol=1e-12, ftol=1e-12, max_nfev=250)
        sse = float(result.fun @ result.fun)
        if best is None or sse < best[0]:
            best = (sse, result)
    sse, result = best
    level0, level_inf, y_h, gamma, delta = _unpack(result.x, upper)
    se = (float("nan"),) * 5
    p_delta = float("nan")
    if compute_se:
        cov = cluster_cov(result.jac, result.fun, country)
        if np.all(np.isfinite(cov)):
            se_v = _scientific_se(result.x, cov, upper)
            se_delta = float(np.sqrt(max(cov[-1, -1], 0.0)))
            p_delta = normal_p(delta / se_delta) if se_delta > 0 else float("nan")
            se = (float(se_v[0]), float(se_v[1]), float(se_v[2]), float(se_v[3]), se_delta)
    return SaturatingFit(
        level0, level_inf, y_h, gamma, delta, se, sse, int(outcome.size),
        int(np.unique(country).size), bool(result.success), "cre", p_delta,
    )


def fit_fixed_ceiling(
    income: np.ndarray,
    outcome: np.ndarray,
    country: np.ndarray,
    ceiling: float,
) -> SaturatingFit:
    """Within-country curve with the upper level fixed. Used when Gate G3 binds."""
    income = np.asarray(income, float)
    outcome = np.asarray(outcome, float)
    country = np.asarray(country)

    def unpack3(theta: np.ndarray) -> tuple[float, float, float]:
        level0 = ceiling / (1.0 + float(np.exp(-theta[0])))
        return level0, float(np.exp(theta[1])), float(np.exp(theta[2]))

    def residual(theta: np.ndarray) -> np.ndarray:
        level0, y_h, gamma = unpack3(theta)
        return demean(outcome - star(income, level0, ceiling, y_h, gamma), country)

    starts = [np.array([_logit(0.5), log(8000), 0.0]), np.array([_logit(0.3), log(15000), log(1.5)])]
    best = None
    for start in starts:
        result = least_squares(residual, start, method="lm", xtol=1e-12, ftol=1e-12, max_nfev=250)
        sse = float(result.fun @ result.fun)
        if best is None or sse < best[0]:
            best = (sse, result)
    sse, result = best
    level0, y_h, gamma = unpack3(result.x)
    cov = cluster_cov(result.jac, result.fun, country)
    se = (float("nan"),) * 5
    if np.all(np.isfinite(cov)):
        # Delta method on (level0, y_h, gamma). The ceiling and the Mundlak term are not free.
        base = np.array([level0, y_h, gamma])
        grads = []
        for i in range(3):
            step = np.array(result.x, float)
            step[i] += 1e-6
            grads.append((np.array(unpack3(step)) - base) / 1e-6)
        var = np.diag(np.column_stack(grads) @ cov @ np.column_stack(grads).T)
        root = np.sqrt(np.maximum(var, 0.0))
        se = (float(root[0]), float("nan"), float(root[1]), float(root[2]), float("nan"))
    return SaturatingFit(
        level0, ceiling, y_h, gamma, float("nan"), se, sse, int(outcome.size),
        int(np.unique(country).size), bool(result.success), "fe", float("nan"),
    )


def kappa_of(half: float) -> float:
    """half-life 0 is immediate adjustment. An infinite half-life is frozen intake."""
    if half == 0:
        return inf
    if half == inf:
        return 0.0
    return log(2) / half


def predict_path(years, income, anchor: float, anchor_income: float, fit: SaturatingFit, half: float, mu_half: float | None = None) -> np.ndarray:
    """Anchored partial adjustment. The first year is the anchor and is returned as observed."""
    years = [int(y) for y in years]
    income = [float(y) for y in income]
    mu0 = anchor - float(star(anchor_income, fit.level0, fit.level_inf, fit.y_h, fit.gamma))
    kappa = kappa_of(half)
    level = anchor
    out = [anchor]
    prev = years[0]
    for year, y in zip(years[1:], income[1:]):
        mu = mu0 if mu_half is None else mu0 * 0.5 ** ((year - years[0]) / mu_half)
        target = float(star(y, fit.level0, fit.level_inf, fit.y_h, fit.gamma)) + mu
        dt = year - prev
        if kappa == inf:
            level = target
        elif kappa != 0:
            level = level + (1 - np.exp(-kappa * dt)) * (target - level)
        out.append(level)
        prev = year
    return np.array(out, float)


def _buckets(year, income, outcome, country) -> dict:
    buckets: dict = {}
    for yr, y, value, code in zip(year, income, outcome, country):
        buckets.setdefault(code, []).append((int(yr), float(y), float(value)))
    for rows in buckets.values():
        rows.sort()
    return buckets


def rmse_half(buckets, fit: SaturatingFit, half: float, origin: int) -> tuple[float, int]:
    error = []
    for rows in buckets.values():
        train = [row for row in rows if row[0] <= origin]
        test = [row for row in rows if row[0] > origin]
        if not train or not test:
            continue
        anchor = train[-1]
        years = [anchor[0], *[row[0] for row in test]]
        income = [anchor[1], *[row[1] for row in test]]
        pred = predict_path(years, income, anchor[2], anchor[1], fit, half)
        error.extend(float(p - row[2]) for p, row in zip(pred[1:], test))
    if not error:
        return float("nan"), 0
    array = np.array(error)
    return float(np.sqrt(np.mean(array ** 2))), int(array.size)


def grid_best(table) -> tuple[float, float]:
    """Half-life with the lowest mean out-of-sample RMSE. Ties break as in Gate G2."""
    mean_rmse: dict[float, list[float]] = {}
    for _origin, half, rmse, n in table:
        if n and np.isfinite(rmse):
            mean_rmse.setdefault(float(half), []).append(float(rmse))
    scored = [(half, float(np.mean(vals))) for half, vals in mean_rmse.items() if vals]
    if not scored:
        raise ValueError("kappa grid has no out-of-sample scores")

    def _rank(item: tuple[float, float]) -> tuple:
        half, rmse = item
        return (rmse, half in (0, inf), 0 if half == inf else abs(half - 25))

    return min(scored, key=_rank)


def select_kappa(year, income, outcome, country, upper, starts, origins, compute_se: bool = True) -> tuple[SaturatingFit, KappaChoice]:
    """Refit the curve on each training origin and score the half-life grid out of sample."""
    year = np.asarray(year)
    income = np.asarray(income, float)
    outcome = np.asarray(outcome, float)
    country = np.asarray(country)
    full = fit_saturating(income, outcome, country, upper, starts, compute_se=compute_se)
    table = []
    buckets = _buckets(year, income, outcome, country)
    train_start = (full.level0, full.level_inf, full.y_h, full.gamma, 0.0 if not np.isfinite(full.delta) else full.delta)
    for origin in origins:
        keep = year <= origin
        if np.unique(country[keep]).size < 5 or keep.sum() < 8:
            continue
        fitted = fit_saturating(income[keep], outcome[keep], country[keep], upper, [train_start], compute_se=False)
        for half in HALVES:
            rmse, n = rmse_half(buckets, fitted, half, origin)
            table.append((float(origin), float(half), rmse, n))
    best_half, best_rmse = grid_best(table)
    assumed = best_half in (0, inf)
    choice = KappaChoice(25.0 if assumed else float(best_half), assumed, best_rmse, tuple(table))
    return full, choice


def fit_omega(income: np.ndarray, omega: np.ndarray, country: np.ndarray, start=(0.4, 9.2)) -> tuple[float, float, tuple[float, float], float, int, int]:
    """Within-country NLS of omega = 1 + eps * Y / (zeta + Y) + country effect."""
    income = np.asarray(income, float)
    omega = np.asarray(omega, float)
    country = np.asarray(country)

    def residual(theta: np.ndarray) -> np.ndarray:
        eps, log_zeta = theta
        share = income / (np.exp(log_zeta) + income)
        return demean(omega - 1.0 - eps * share, country)

    result = least_squares(residual, np.array(start, float), method="lm", xtol=1e-12, ftol=1e-12, max_nfev=200)
    eps, log_zeta = (float(v) for v in result.x)
    zeta = float(np.exp(log_zeta))
    cov = cluster_cov(result.jac, result.fun, country)
    if np.all(np.isfinite(cov)):
        # zeta = exp(log_zeta); eps is untransformed.
        se_eps = float(np.sqrt(max(cov[0, 0], 0.0)))
        se_zeta = float(zeta * np.sqrt(max(cov[1, 1], 0.0)))
    else:
        se_eps = se_zeta = float("nan")
    return eps, zeta, (se_eps, se_zeta), float(result.fun @ result.fun), int(omega.size), int(np.unique(country).size)


def fit_fixed_level(income, outcome, country, level_inf: float, compute_se: bool = True) -> SaturatingFit:
    """Pooled curve with the upper level held fixed. level0 stays below that level."""
    income = np.asarray(income, float)
    outcome = np.asarray(outcome, float)
    country = np.asarray(country)
    centred = mundlak(np.log(income), country)

    def unpack(theta: np.ndarray) -> tuple[float, float, float, float]:
        level0 = level_inf / (1.0 + float(np.exp(-theta[0])))
        return level0, float(np.exp(theta[1])), float(np.exp(theta[2])), float(theta[3])

    def residual(theta: np.ndarray) -> np.ndarray:
        level0, y_h, gamma, delta = unpack(theta)
        return outcome - star(income, level0, level_inf, y_h, gamma) - delta * centred

    starts = [np.array([_logit(0.35), log(12000), 0.0, 0.0]), np.array([_logit(0.55), log(20000), log(1.2), 0.0])]
    best = None
    for start in starts:
        result = least_squares(residual, start, method="lm", xtol=1e-12, ftol=1e-12, max_nfev=200)
        sse = float(result.fun @ result.fun)
        if best is None or sse < best[0]:
            best = (sse, result)
    sse, result = best
    level0, y_h, gamma, delta = unpack(result.x)
    se = (float("nan"),) * 5
    p_delta = float("nan")
    if compute_se:
        cov = cluster_cov(result.jac, result.fun, country)
        if np.all(np.isfinite(cov)) and cov[-1, -1] >= 0:
            se_delta = float(np.sqrt(cov[-1, -1]))
            p_delta = normal_p(delta / se_delta) if se_delta > 0 else float("nan")
            se = (float("nan"), float("nan"), float("nan"), float("nan"), se_delta)
    return SaturatingFit(
        level0, float(level_inf), y_h, gamma, delta, se, sse, int(outcome.size),
        int(np.unique(country).size), bool(result.success), "ceiling", p_delta,
    )


def sse_at_ceiling(income, outcome, country, ceiling: float) -> float:
    """Pooled residual sum of squares with the upper level held fixed."""
    income = np.asarray(income, float)
    outcome = np.asarray(outcome, float)
    centred = mundlak(np.log(income), country)

    def residual(theta: np.ndarray) -> np.ndarray:
        level0 = ceiling / (1.0 + float(np.exp(-theta[0])))
        fitted = star(income, level0, ceiling, float(np.exp(theta[1])), float(np.exp(theta[2])))
        return outcome - fitted - float(theta[3]) * centred

    start = np.array([_logit(0.45), log(10000), 0.0, 0.0])
    result = least_squares(residual, start, method="lm", xtol=1e-10, ftol=1e-10, max_nfev=120)
    return float(result.fun @ result.fun)


def project_omega(anchor: float, income, anchor_income: float, eps: float, zeta: float) -> np.ndarray:
    income = np.asarray(income, float)
    gap = income / (zeta + income) - anchor_income / (zeta + anchor_income)
    return anchor + eps * gap


def expit(eta: np.ndarray) -> np.ndarray:
    eta = np.asarray(eta, float)
    return np.where(eta >= 0, 1 / (1 + np.exp(-eta)), np.exp(eta) / (1 + np.exp(eta)))


def fit_fractional_logit(log_y: np.ndarray, share: np.ndarray, country: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, int, int]:
    """Bernoulli quasi-likelihood for a fractional loss share, with a Mundlak term."""
    log_y = np.asarray(log_y, float)
    share = np.clip(np.asarray(share, float), 0.0, 1.0)
    country = np.asarray(country)
    design = np.column_stack([np.ones(log_y.size), log_y, mundlak(log_y, country)])

    def nll(theta: np.ndarray) -> float:
        prob = np.clip(expit(design @ theta), 1e-12, 1 - 1e-12)
        return float(-np.sum(share * np.log(prob) + (1 - share) * np.log(1 - prob)))

    result = minimize(nll, np.zeros(3), method="BFGS")
    theta = np.asarray(result.x, float)
    prob = np.clip(expit(design @ theta), 1e-12, 1 - 1e-12)
    weight = prob * (1 - prob)
    hessian = design.T @ (design * weight[:, None])
    scores = (share - prob)[:, None] * design
    try:
        bread = np.linalg.inv(hessian)
    except np.linalg.LinAlgError:
        return theta, np.full(3, np.nan), nll(theta), int(share.size), int(np.unique(country).size)
    meat = np.zeros((3, 3))
    inv = _index(country)
    for group in range(int(inv.max()) + 1):
        block = scores[inv == group].sum(axis=0)
        meat += np.outer(block, block)
    n, k, g = share.size, 3, int(inv.max()) + 1
    scale = g / (g - 1) * (n - 1) / (n - k) if g > 1 and n > k else 1.0
    cov = scale * bread @ meat @ bread
    return theta, np.sqrt(np.maximum(np.diag(cov), 0.0)), nll(theta), int(share.size), g


def project_loss(anchor: float, income, anchor_income: float, beta: float) -> np.ndarray:
    income = np.asarray(income, float)
    anchor = float(anchor)
    if anchor <= 0 or anchor >= 1:
        return np.full(income.shape, anchor)
    logit0 = log(anchor / (1 - anchor))
    return expit(logit0 + beta * (np.log(income) - log(anchor_income)))


def _check_static_curve() -> None:
    rng = np.random.default_rng(0)
    countries, years = 50, np.array([1990, 1995, 2000, 2005, 2010, 2015, 2018])
    country = np.repeat(np.arange(countries), years.size)
    year = np.tile(years, countries)
    base = rng.uniform(8.2, 10.2, countries)
    income = np.exp(np.repeat(base, years.size) + np.tile((years - 1990) * 0.012, countries))
    truth = pack(0.09, 0.18, 12000, 1.4, 0.02, 0.35)
    level0, level_inf, y_h, gamma, delta = _unpack(truth, 0.35)
    centred = mundlak(np.log(income), country)
    outcome = star(income, level0, level_inf, y_h, gamma) + delta * centred
    outcome = outcome + rng.normal(0, 0.001, outcome.size)
    fit = fit_saturating(income, outcome, country.astype(str), 0.35, [(0.09, 0.18, 12000, 1.4, 0.02)])
    if abs(fit.level_inf - 0.18) > 0.01 or abs(fit.gamma - 1.4) > 0.15 or abs(fit.delta - 0.02) > 0.01:
        raise AssertionError(
            f"curve not recovered: inf {fit.level_inf:.4f} gamma {fit.gamma:.3f} delta {fit.delta:.4f}"
        )
    _fitted, choice = select_kappa(
        year, income, outcome, country.astype(str), 0.35,
        [(0.09, 0.18, 12000, 1.4, 0.02)], (2000, 2005, 2010),
    )
    by_half: dict[float, list[float]] = {}
    for _origin, half, rmse, _n in choice.table:
        by_half.setdefault(half, []).append(rmse)
    best = min(by_half, key=lambda half: float(np.mean(by_half[half])))
    if best != 0:
        raise AssertionError(f"static panel should pick immediate adjustment, picked {best}: {by_half}")


def _check_kappa_and_multipliers() -> None:
    rng = np.random.default_rng(1)
    fit = SaturatingFit(0.08, 0.20, 10000, 1.5, 0.0, (0, 0, 0, 0, 0), 0, 0, 0, True, "cre", 1.0)
    years = np.array([1990, 1995, 2000, 2005, 2010, 2015, 2018])
    income_path = np.array([4000, 6000, 9000, 14000, 22000, 32000, 45000], float)
    anchor = float(star(income_path[0], fit.level0, fit.level_inf, fit.y_h, fit.gamma))
    early = predict_path(years[:5], income_path[:5], anchor, income_path[0], fit, 25)
    # The hold-out re-anchors at the last training wave, so the known path is generated from that wave.
    rolled = predict_path(years[4:], income_path[4:], float(early[-1]), income_path[4], fit, 25)
    path = np.concatenate([early, rolled[1:]])
    buckets = {"A": list(zip(years.tolist(), income_path.tolist(), path.tolist()))}
    scores = {half: rmse_half(buckets, fit, half, 2010)[0] for half in HALVES}
    if min(scores, key=scores.get) != 25 or scores[25] > 1e-8:
        raise AssertionError(f"known curve did not recover the 25-year path: {scores}")

    countries = 40
    codes = np.repeat(np.arange(countries).astype(str), years.size)
    y = np.exp(np.repeat(rng.uniform(8.0, 10.5, countries), years.size) + np.tile((years - 1990) * 0.03, countries))
    effect = np.repeat(rng.normal(0, 0.05, countries), years.size)
    omega = 1 + 0.35 * y / (8000 + y) + effect
    eps, zeta, _se, _sse, _n, _g = fit_omega(y, omega, np.array(codes), start=(0.35, log(8000)))
    if abs(eps - 0.35) > 0.05 or abs(zeta - 8000) / 8000 > 0.25:
        raise AssertionError(f"omega not recovered: eps {eps:.3f} zeta {zeta:.0f}")

    log_y = np.log(y)
    prob = expit(-1.2 - 0.25 * (log_y - log_y.mean()))
    theta, _se_l, _nll, _n, _g = fit_fractional_logit(log_y, prob, np.array(codes))
    if theta[1] >= 0 or abs(theta[1] - (-0.25)) > 0.05:
        raise AssertionError(f"loss slope not recovered: {theta}")

    frozen = predict_path([2010, 2015, 2018], [1000, 2000, 3000], 0.12, 1000, fit, inf)
    instant = predict_path([2010, 2018], [1000, 5000], 0.12, 1000, fit, 0)
    if abs(frozen[-1] - 0.12) > 1e-12:
        raise AssertionError("infinite half-life moved the anchor")
    target = 0.12 + float(star(5000, fit.level0, fit.level_inf, fit.y_h, fit.gamma) - star(1000, fit.level0, fit.level_inf, fit.y_h, fit.gamma))
    if abs(instant[-1] - target) > 1e-8:
        raise AssertionError(f"zero half-life {instant[-1]} != static target {target}")


def self_check() -> None:
    _check_static_curve()
    _check_kappa_and_multipliers()


if __name__ == "__main__":
    self_check()
    print("model_fit checks passed")
