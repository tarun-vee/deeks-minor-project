import json
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

NAME = "region2"
B = 700      # block size in pixels (21 km at 30 m)
G = 128      # gap between blocks in pixels (3.8 km), >= max profile length
MIN_VALID = 0.95

with rasterio.open(f"data/processed/{NAME}_masked.tif") as ds:
    dem = ds.read(1).astype("float32")
    dem[dem == ds.nodata] = np.nan
H, W = dem.shape

# Cut into blocks with gaps between them
blocks = []
r = 0
while r + B <= H:
    c = 0
    while c + B <= W:
        blk = dem[r:r + B, c:c + B]
        valid = float((~np.isnan(blk)).mean())
        if valid >= MIN_VALID:
            gy, gx = np.gradient(blk)
            slope = float(np.nanmean(np.hypot(gx, gy)))   # metres per pixel
            blocks.append({"row": r, "col": c, "valid": valid, "roughness": slope})
        c += B + G
    r += B + G

print("Usable blocks:", len(blocks))

# Sort by roughness, cut into 3 groups (flat / moderate / rugged),
# and give each group 1 test block, 1 val block, and the rest to train
blocks.sort(key=lambda b: b["roughness"])
rng = np.random.default_rng(42)
for g in np.array_split(np.arange(len(blocks)), 3):
    g = rng.permutation(g)
    blocks[g[0]]["split"] = "test"
    blocks[g[1]]["split"] = "val"
    for i in g[2:]:
        blocks[i]["split"] = "train"

# Save each block and a metadata table
for i, b in enumerate(blocks):
    b["id"] = f"{NAME}_b{i:02d}"
    arr = dem[b["row"]:b["row"] + B, b["col"]:b["col"] + B]
    np.save(f"data/processed/{b['id']}_{b['split']}.npy", arr)
with open(f"data/processed/{NAME}_blocks.json", "w") as f:
    json.dump(blocks, f, indent=2)

for s in ["train", "val", "test"]:
    rs = [b["roughness"] for b in blocks if b["split"] == s]
    print(f"{s}: {len(rs)} blocks, roughness min/mean/max = "
          f"{min(rs):.2f} / {np.mean(rs):.2f} / {max(rs):.2f}")

# Map of the splits
colors = {"train": "tab:blue", "val": "tab:orange", "test": "tab:red"}
fig, ax = plt.subplots(figsize=(8, 7))
ax.imshow(dem, cmap="terrain", alpha=0.6)
for b in blocks:
    ax.add_patch(Rectangle((b["col"], b["row"]), B, B, fill=False,
                           edgecolor=colors[b["split"]], linewidth=3))
    ax.text(b["col"] + 20, b["row"] + 60, b["split"], color=colors[b["split"]], fontsize=9)
plt.title(f"{NAME} block split")
plt.savefig(f"results/{NAME}_splits.png", dpi=120)