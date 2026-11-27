import numpy as np

def add_gaussian(X, sigma, rng):
    return X + rng.normal(0, sigma, X.shape).astype("float32") if sigma > 0 else X

def add_bias(X, bias_std, rng):
    """Constant altitude offset per profile (barometric / calibration error)."""
    if bias_std <= 0:
        return X
    return X + rng.normal(0, bias_std, (len(X), 1)).astype("float32")

def add_drift(X, drift_m, rng):
    """Linear drift: each profile gets a ramp whose total change is ~N(0, drift_m)."""
    if drift_m <= 0:
        return X
    t = np.linspace(0, 1, X.shape[1], dtype="float32")[None, :]
    return X + rng.normal(0, drift_m, (len(X), 1)).astype("float32") * t

def sparsify(X, keep_frac, rng):
    """Keep a random subset of samples (endpoints always kept); linearly interpolate the rest
    so the input length stays fixed. Returns (X_out, mask) where mask=1 for kept samples."""
    n = X.shape[1]
    mask = np.ones(X.shape, dtype="float32")
    if keep_frac >= 1.0:
        return X, mask
    k = max(2, int(round(keep_frac * n)))
    out = np.empty_like(X)
    grid = np.arange(n)
    for i in range(len(X)):
        inner = rng.choice(np.arange(1, n - 1), size=k - 2, replace=False)
        keep = np.sort(np.concatenate([[0], inner, [n - 1]]))
        out[i] = np.interp(grid, keep, X[i, keep])
        mask[i] = 0
        mask[i, keep] = 1
    return out, mask

def degrade(X, sigma=0.0, bias=0.0, drift=0.0, keep=1.0, seed=0):
    """One entry point for all error sources. Same seed gives the same noisy result."""
    rng = np.random.default_rng(seed)
    Y = add_gaussian(X, sigma, rng)
    Y = add_bias(Y, bias, rng)
    Y = add_drift(Y, drift, rng)
    Y, mask = sparsify(Y, keep, rng)
    return Y.astype("float32"), mask

# --- Fixed test conditions ---------------------------------------------------
SIGMAS = [0, 1, 2, 5, 10, 20]       # Gaussian noise, metres
KEEPS = [1.0, 0.75, 0.5, 0.25]      # fraction of samples kept
BIASES = [0, 5, 20]                 # constant offset, metres
DRIFTS = [0, 5, 20]                 # drift over the profile, metres

if __name__ == "__main__":
    d = np.load("data/processed/region2_dataset.npz")
    out = {}
    for split in ["val", "test"]:
        X = d[f"{split}_q_X"]
        out[f"{split}_clean"] = X
        for s in SIGMAS:
            out[f"{split}_sigma{s}"], _ = degrade(X, sigma=s, seed=100 + s)
        for k in KEEPS:
            out[f"{split}_keep{int(k*100)}"], _ = degrade(X, keep=k, seed=200 + int(k * 100))
        for b in BIASES:
            out[f"{split}_bias{b}"], _ = degrade(X, sigma=2, bias=b, seed=300 + b)
        for dr in DRIFTS:
            out[f"{split}_drift{dr}"], _ = degrade(X, sigma=2, drift=dr, seed=400 + dr)
        # one combined, harder condition
        out[f"{split}_combined"], _ = degrade(X, sigma=5, bias=5, drift=5, keep=0.5, seed=500)

    np.savez("data/processed/region2_conditions.npz", **out)

    # Sanity: how bad is each noise level relative to the signal?
    X = d["test_q_X"]
    sig_std = X.std(1)
    print("Signal std p10/p50/p90:", np.percentile(sig_std, [10, 50, 90]).round(1))
    for s in SIGMAS:
        Y = out[f"test_sigma{s}"]
        rmse = np.sqrt(((Y - X) ** 2).mean())
        print(f"sigma={s:2d}  actual noise RMSE={rmse:5.2f} m   median SNR={np.median(sig_std / max(rmse, 1e-6)):.1f}")
    print("Keys saved:", len(out))