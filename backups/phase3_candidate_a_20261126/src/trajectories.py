import json
import numpy as np
from scipy.ndimage import map_coordinates

NAME = "region2"
PX = 30.0                    # pixel size in metres
N_SAMPLES = 64               # samples per profile
SPACING_M = 60.0             # distance between samples
SP = SPACING_M / PX          # spacing in pixels
N_HEAD = 8                   # database headings (45 degree steps)
HEADINGS = np.arange(N_HEAD) * 2 * np.pi / N_HEAD
STRIDE = 4                   # database grid step in pixels (120 m); raise to 8 if memory is tight
MARGIN = int(np.ceil((N_SAMPLES - 1) * SP)) + 2   # keeps a profile inside the block

def load_blocks(split):
    with open(f"data/processed/{NAME}_blocks.json") as f:
        meta = json.load(f)
    out = []
    for b in meta:
        if b["split"] == split:
            b["arr"] = np.load(f"data/processed/{b['id']}_{split}.npy")
            out.append(b)
    return out

def sample_profiles(arr, rs, cs, th):
    """Bilinear elevation along straight lines. rs, cs = start (pixels), th = heading (rad)."""
    i = np.arange(N_SAMPLES) * SP
    rr = rs[:, None] + i[None, :] * np.sin(th)[:, None]
    cc = cs[:, None] + i[None, :] * np.cos(th)[:, None]
    # order=1 keeps NaN local; order>1 would spread NaN across the whole output
    prof = map_coordinates(arr, np.stack([rr, cc]), order=1, mode="constant", cval=np.nan)
    ok = ~np.isnan(prof).any(axis=1)
    return prof.astype("float32"), ok

def random_samples(blocks, n, rng, discrete_heading=True):
    """n random profiles, start positions continuous (off-grid), headings from the database set."""
    X, XY, H, BID = [], [], [], []
    per = int(np.ceil(n * 1.3 / len(blocks)))          # oversample, then drop NaN profiles
    for bi, b in enumerate(blocks):
        size = b["arr"].shape[0]
        rs = rng.uniform(0, size - MARGIN, per)
        cs = rng.uniform(0, size - MARGIN, per)
        if discrete_heading:
            hi = rng.integers(0, N_HEAD, per)
            th = HEADINGS[hi]
        else:
            th = rng.uniform(0, 2 * np.pi, per)
            hi = np.full(per, -1)
        prof, ok = sample_profiles(b["arr"], rs, cs, th)
        X.append(prof[ok])
        XY.append(np.stack([(b["row"] + rs[ok]) * PX, (b["col"] + cs[ok]) * PX], 1))
        H.append(hi[ok]); BID.append(np.full(ok.sum(), bi))
    X, XY, H, BID = map(np.concatenate, (X, XY, H, BID))
    idx = rng.permutation(len(X))[:n]
    return X[idx], XY[idx].astype("float32"), H[idx], BID[idx]

def build_database(blocks):
    X, XY, H, BID = [], [], [], []
    for bi, b in enumerate(blocks):
        size = b["arr"].shape[0]
        g = np.arange(0, size - MARGIN, STRIDE, dtype=float)
        R, C = np.meshgrid(g, g, indexing="ij")
        for hi, th in enumerate(HEADINGS):
            rs, cs = R.ravel(), C.ravel()
            prof, ok = sample_profiles(b["arr"], rs, cs, np.full(len(rs), th))
            X.append(prof[ok])
            XY.append(np.stack([(b["row"] + rs[ok]) * PX, (b["col"] + cs[ok]) * PX], 1))
            H.append(np.full(ok.sum(), hi)); BID.append(np.full(ok.sum(), bi))
    return (np.concatenate(X), np.concatenate(XY).astype("float32"),
            np.concatenate(H), np.concatenate(BID))

if __name__ == "__main__":
    N_TRAIN, N_QUERY = 100_000, 3000
    out = {}

    train_blocks = load_blocks("train")
    X, XY, H, B = random_samples(train_blocks, N_TRAIN, np.random.default_rng(1))
    out.update(train_X=X, train_xy=XY, train_head=H, train_block=B)

    for split, seed in [("val", 2), ("test", 3)]:
        blocks = load_blocks(split)
        X, XY, H, B = random_samples(blocks, N_QUERY, np.random.default_rng(seed))
        out.update({f"{split}_q_X": X, f"{split}_q_xy": XY, f"{split}_q_head": H, f"{split}_q_block": B})
        X, XY, H, B = build_database(blocks)
        out.update({f"{split}_db_X": X, f"{split}_db_xy": XY, f"{split}_db_head": H, f"{split}_db_block": B})

    np.savez(f"data/processed/{NAME}_dataset.npz", **out)

    for k, v in out.items():
        if k.endswith("_X"):
            print(f"{k:12s} shape={v.shape}  profile std (roughness) "
                  f"p10/p50/p90 = {np.percentile(v.std(1), [10, 50, 90]).round(1)}")