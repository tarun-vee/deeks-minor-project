import rasterio, numpy as np

with rasterio.open("data/raw/region1.tif") as ds:
    print("CRS:", ds.crs)
    print("Size (w x h):", ds.width, ds.height)
    print("Pixel size:", ds.res)
    print("Bounds:", ds.bounds)
    print("Nodata:", ds.nodata)
    dem = ds.read(1).astype("float32")

valid = dem if ds.nodata is None else dem[dem != ds.nodata]
print("Elev min/max/mean:", valid.min(), valid.max(), valid.mean())

import matplotlib.pyplot as plt
plt.imshow(np.ma.masked_equal(dem, ds.nodata) if ds.nodata is not None else dem, cmap="terrain")
plt.colorbar(label="Elevation (m)")
plt.savefig("results/region1_dem.png", dpi=150)