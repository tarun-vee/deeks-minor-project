import numpy as np
import rasterio
from scipy import ndimage
import matplotlib.pyplot as plt

NAME = "region2"
with rasterio.open(f"data/processed/{NAME}_utm.tif") as ds:
    dem = ds.read(1).astype("float32")
    meta = ds.meta.copy()
    dem[dem == ds.nodata] = np.nan

# Sea = near-zero elevation, in large connected blobs only
low = np.nan_to_num(dem, nan=999) <= 1.0
labels, n = ndimage.label(low)
sizes = ndimage.sum(low, labels, range(1, n + 1))
sea = np.isin(labels, [i + 1 for i, s in enumerate(sizes) if s > 5000])

# Grow the mask a little to remove flat beaches and estuary edges
sea = ndimage.binary_dilation(sea, iterations=10)
dem[sea] = np.nan

print("Sea masked: %.1f%%" % (100 * sea.mean()))
print("Valid land pixels: %.1f%%" % (100 * (~np.isnan(dem)).mean()))
print("Land elevation min/max/mean:", np.nanmin(dem), np.nanmax(dem), round(float(np.nanmean(dem)), 1))

out = dem.copy()
out[np.isnan(out)] = -9999
meta.update(nodata=-9999, dtype="float32")
with rasterio.open(f"data/processed/{NAME}_masked.tif", "w", **meta) as dst:
    dst.write(out, 1)

plt.figure(figsize=(8, 7))
plt.imshow(dem, cmap="terrain")
plt.colorbar(label="Elevation (m)")
plt.title(f"{NAME} after sea mask")
plt.savefig(f"results/{NAME}_masked.png", dpi=120)