import time
import numpy as np
import pandas as pd
import torch

SPLIT = "test"
TOL = 150.0       # metres; a match counts as correct if within this distance
N_Q = 1000        # queries per condition; set to 3000 for the final run
CHUNK = 50        # queries per batch; reduce to 25 if you run out of memory
N_MAD = 300       # MAD is slow (no matrix-multiply trick), so use fewer queries
EPS = 1e-6
KMAX = 5

def detrended_std(X):
    """Roughness that ignores the overall slope of the profile."""
    n = X.shape[1]
    t = np.arange(n) - (n - 1) / 2
    slope = (X * t).sum(1) / (t ** 2).sum()
    resid = X - X.mean(1, keepdims=True) - slope[:, None] * t
    return resid.std(1)

def prepare_db(DB):
    D = torch.from_numpy(DB.astype(np.float64))     # float64 avoids precision loss in raw MSE
    Dc = D - D.mean(1, keepdim=True)
    return {
        "D": D, "Dn": (D ** 2).sum(1),
        "Dc": Dc, "Dcn": (Dc ** 2).sum(1),
        "Dcu": Dc / (Dc.norm(dim=1, keepdim=True) + EPS),
        "Dc32": Dc.float(),
    }

def search(Q, P, method, k=KMAX):
    Qt = torch.from_numpy(Q.astype(np.float64))
    out = []
    for i in range(0, len(Qt), CHUNK):
        q = Qt[i:i + CHUNK]
        if method == "mse_raw":
            d = (q ** 2).sum(1, keepdim=True) - 2 * q @ P["D"].T + P["Dn"][None]
            idx = d.topk(k, dim=1, largest=False).indices
        elif method == "mse_demean":
            qc = q - q.mean(1, keepdim=True)
            d = (qc ** 2).sum(1, keepdim=True) - 2 * qc @ P["Dc"].T + P["Dcn"][None]
            idx = d.topk(k, dim=1, largest=False).indices
        elif method == "ncc":
            qc = q - q.mean(1, keepdim=True)
            qu = qc / (qc.norm(dim=1, keepdim=True) + EPS)
            idx = (qu @ P["Dcu"].T).topk(k, dim=1, largest=True).indices
        elif method == "mad_demean":
            qc = (q - q.mean(1, keepdim=True)).float()
            idx = torch.cdist(qc, P["Dc32"], p=1).topk(k, dim=1, largest=False).indices
        out.append(idx)
    return torch.cat(out).numpy()

def metrics(idx, q_xy, db_xy, bins):
    d_all = np.linalg.norm(db_xy[idx] - q_xy[:, None, :], axis=2)   # (nq, k) distance in metres
    err = d_all[:, 0]
    hit1 = d_all[:, 0] <= TOL
    res = {
        "top1_acc": hit1.mean(),
        "top5_acc": (d_all.min(1) <= TOL).mean(),
        "mean_err_m": err.mean(),
        "median_err_m": np.median(err),
        "rmse_m": np.sqrt((err ** 2).mean()),
        "p90_err_m": np.percentile(err, 90),
    }
    for name, m in bins.items():
        res[f"top1_{name}"] = hit1[m].mean() if m.any() else np.nan
    return res

if __name__ == "__main__":
    d = np.load("data/processed/region2_dataset.npz")
    c = np.load("data/processed/region2_conditions.npz")
    DB, DBxy = d[f"{SPLIT}_db_X"], d[f"{SPLIT}_db_xy"]
    Qxy = d[f"{SPLIT}_q_xy"]
    P = prepare_db(DB)

    # roughness bins from the CLEAN queries (detrended std split into tertiles)
    rough = detrended_std(d[f"{SPLIT}_q_X"])[:N_Q]
    t1, t2 = np.percentile(rough, [33.3, 66.7])
    bins = {"flat": rough <= t1, "moderate": (rough > t1) & (rough <= t2), "rugged": rough > t2}
    print(f"Roughness (detrended std) tertile edges: {t1:.1f} m, {t2:.1f} m")

    skip = {f"{SPLIT}_sigma0", f"{SPLIT}_keep100"}          # identical to clean
    conds = [k for k in c.files if k.startswith(SPLIT + "_") and k not in skip]
    methods = ["mse_raw", "mse_demean", "ncc", "mad_demean"]

    rows = []
    for cond in conds:
        Q = c[cond][:N_Q]
        for m in methods:
            n = min(N_MAD, len(Q)) if m == "mad_demean" else len(Q)
            t0 = time.time()
            idx = search(Q[:n], P, m)
            dt = time.time() - t0
            bn = {k: v[:n] for k, v in bins.items()}
            r = metrics(idx, Qxy[:n], DBxy, bn)
            r.update(condition=cond.replace(SPLIT + "_", ""), method=m, n_queries=n,
                     sec_per_query=dt / n)
            rows.append(r)
            print(f"{r['condition']:10s} {m:11s} top1={r['top1_acc']:.3f} "
                  f"median_err={r['median_err_m']:6.1f} m  ({dt:.0f}s)")

    df = pd.DataFrame(rows)
    df.to_csv(f"results/baseline_{SPLIT}.csv", index=False)
    print("Saved results/baseline_test.csv")