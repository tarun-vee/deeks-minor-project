import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

def reproject_dem(src_path, dst_path, dst_crs="EPSG:32643", res=30):
    with rasterio.open(src_path) as src:
        transform, w, h = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds, resolution=res)
        meta = src.meta.copy()
        meta.update(crs=dst_crs, transform=transform, width=w, height=h,
                    nodata=-9999, dtype="float32")
        with rasterio.open(dst_path, "w", **meta) as dst:
            reproject(
                source=rasterio.band(src, 1), destination=rasterio.band(dst, 1),
                src_transform=src.transform, src_crs=src.crs,
                dst_transform=transform, dst_crs=dst_crs,
                dst_nodata=-9999, resampling=Resampling.bilinear)

reproject_dem("data/raw/region1.tif", "data/processed/region1_utm.tif")