"""Small deterministic histogram gradient booster for weekly generation."""
import numpy as np

BINS = 32


def encode(values, edges):
    return np.column_stack([np.searchsorted(cuts, col) for cuts, col in zip(edges, values.T)])


def apply_tree(tree, codes):
    if isinstance(tree, float):
        return tree
    j, split, left, right = tree
    return np.where(codes[:, j] <= split, apply_tree(left, codes), apply_tree(right, codes))


def fit_tree(codes, gradient, weight, depth=2):
    """Fit a shallow weighted least-squares tree to the negative gradient."""
    def leaf():
        return float(0.07 * (gradient @ weight) / (weight.sum() + 2))

    n, p = codes.shape
    if depth == 0 or n < 24:
        return leaf()
    index = (codes + BINS * np.arange(p)).ravel()

    def histogram(values):
        bins = np.bincount(index, weights=np.repeat(values, p), minlength=BINS*p)
        return bins.reshape(p, BINS).cumsum(axis=1)

    size = histogram(np.ones(n))
    w = histogram(weight)
    g = histogram(weight * gradient)
    total = g[:, -1:]
    mass = w[:, -1:]
    gain = g*g/(w+2) + (total-g)**2/(mass-w+2) - total**2/(mass+2)
    gain[(size < 12) | (size > n-12)] = -np.inf
    j, split = np.unravel_index(gain.argmax(), gain.shape)
    if gain[j, split] <= 0:
        return leaf()
    mask = codes[:, j] <= split
    return (int(j), int(split), *(fit_tree(codes[m], gradient[m], weight[m], depth-1)
                                  for m in (mask, ~mask)))


def fit_boosted(x, y, cutoff, lead, loss):
    if loss not in ("huber", "squared"):
        raise ValueError(loss)
    due = y.index + np.timedelta64(lead*7, "D")
    labels = y.shift(-lead)
    keep = (due < cutoff) & labels.notna() & y.notna()
    x = x.loc[keep].drop(columns=x.filter(like="shutdown_").columns).dropna(axis=1, how="all")
    if len(x) < 80:
        raise ValueError("Insufficient training history")
    fill = x.median().to_numpy()
    a = np.where(x.isna(), fill, x.to_numpy(dtype=float))
    edges = np.quantile(a, np.arange(1, BINS)/BINS, axis=0).T.copy()
    codes = encode(a, edges)
    actual = labels.loc[keep].to_numpy(dtype=float)
    weights = np.exp2(-(cutoff-due[keep]).days.to_numpy()/1095)
    base = float(np.median(actual))
    delta = max(float(np.median(np.abs(actual-base))), 1e-8)
    fitted = np.full(len(a), base)
    trees = []
    for _ in range(64):
        gradient = actual - fitted
        if loss == "huber":
            gradient = gradient.clip(-delta, delta)
        tree = fit_tree(codes, gradient, weights)
        fitted += apply_tree(tree, codes)
        trees.append(tree)
    return dict(columns=list(x), lead=lead, fill=fill, edges=edges, base=base, trees=trees,
                loss=loss, maximum=float(actual.max()), last_label=str(due[keep].max().date()), rows=len(x))


def predict_boosted(model, x):
    a = np.where(x.isna(), model["fill"], x.to_numpy(dtype=float))
    codes = encode(a, model["edges"])
    result = np.full(len(x), model["base"])
    for tree in model["trees"]:
        result += apply_tree(tree, codes)
    return result.clip(0, model["maximum"])
