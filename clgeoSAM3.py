"""
clgeoSAM3.py
------------
Approach 1 — AMG + Spectral Post-Filter (with tiling + comparison)

Three methods compared:
  A) NDVI-only      — threshold + morphological cleanup (fast baseline)
  B) SAM tiled+NDVI — tile image into patches, run SAM per tile, stitch,
                       then filter by NDVI and segment size
  C) Side-by-side comparison of A vs B

The tiling solves SAM's resolution problem: SAM resizes input to 1024x1024
internally, so on a 1672x1636 image individual trees (~5-10 px) shrink to
just 2-4 px. By processing 512x512 tiles, each tree becomes 10-20 px in
SAM-space, letting SAM resolve individual canopies.

Inputs:
  midGTiffs/NAIP_RGB.tif  — 3-band natural colour
  midGTiffs/NAIP_N.tif    — single-band NIR
  midGTiffs/NAIP_R.tif    — single-band Red

Outputs (in outputs3/):
  ndvi_only_canopy.tif        — binary mask from NDVI thresholding alone
  sam_tiled_canopy.tif        — binary mask from SAM tiled + NDVI filter
  tree_canopies.gpkg          — vector polygons (SAM method)
  comparison_map.png          — side-by-side visual comparison
  ndvi.png                    — NDVI heatmap
  segment_stats.csv           — per-segment stats
"""

import os
import time
import urllib.request

import numpy as np
import rasterio
import rasterio.features
import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
import torch
from scipy import ndimage
from shapely.geometry import shape
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator


# ── Paths ─────────────────────────────────────────────────────────────────────

BASE_DIR   = "C:/Users/rashm/OneDrive/Desktop/DAEMON/geoSAM"
TIFF_DIR   = os.path.join(BASE_DIR, "midGTiffs")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs3")
CHECKPOINT = os.path.join(BASE_DIR, "checkpoints2", "sam_vit_b_01ec64.pth")
CKPT_URL   = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"

RGB_PATH = os.path.join(TIFF_DIR, "NAIP_RGB.tif")
NIR_PATH = os.path.join(TIFF_DIR, "NAIP_N.tif")
RED_PATH = os.path.join(TIFF_DIR, "NAIP_R.tif")

# ── Tunable parameters ───────────────────────────────────────────────────────

NDVI_THRESHOLD = 0.4    # higher than 0.3 to exclude grass (grass ~0.3-0.5, trees ~0.5+)
TILE_SIZE      = 512    # pixels per tile side (SAM upscales each to 1024x1024)
TILE_OVERLAP   = 64     # overlap in pixels to avoid edge artifacts
MIN_TREE_AREA  = 10     # minimum segment area in m² (filter tiny noise)
MAX_TREE_AREA  = 5000   # maximum segment area in m² (filter fields/large blobs)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(CHECKPOINT), exist_ok=True)


# ── Download checkpoint ───────────────────────────────────────────────────────

if not os.path.exists(CHECKPOINT):
    print("Downloading SAM vit_b checkpoint (~375 MB)...")
    def _progress(blocks, block_size, total):
        print(f"\r  {min(blocks * block_size / total * 100, 100):.1f}%", end="", flush=True)
    urllib.request.urlretrieve(CKPT_URL, CHECKPOINT, reporthook=_progress)
    print("\nCheckpoint ready.")
else:
    print(f"Checkpoint found: {os.path.basename(CHECKPOINT)}")


# ── Load rasters ──────────────────────────────────────────────────────────────

print("\nLoading rasters...")

with rasterio.open(RGB_PATH) as src:
    rgb_bands = src.read()                # (3, H, W) uint8
    transform = src.transform
    crs = src.crs
    pixel_area_m2 = abs(transform.a * transform.e)
    height, width = src.height, src.width

image = np.moveaxis(rgb_bands, 0, -1)    # (H, W, 3) for SAM

with rasterio.open(NIR_PATH) as src:
    nir = src.read(1).astype(np.float32)

with rasterio.open(RED_PATH) as src:
    red = src.read(1).astype(np.float32)

print(f"Image: {width}x{height} px, CRS: {crs}, pixel area: {pixel_area_m2} m^2")


# ══════════════════════════════════════════════════════════════════════════════
# METHOD A: NDVI-only baseline
# ══════════════════════════════════════════════════════════════════════════════
#
# NDVI = (NIR - Red) / (NIR + Red)
#
# Chlorophyll absorbs red light but leaf cell structure reflects NIR strongly.
# Healthy trees typically have NDVI > 0.5; grass is 0.3–0.5; bare ground < 0.2.
#
# Steps:
#   1. Threshold NDVI to get a binary vegetation mask
#   2. Morphological opening (erode then dilate) removes small noise specks
#   3. Morphological closing (dilate then erode) fills small holes in canopies
#   4. Connected-component labelling finds individual blobs
#   5. Filter by size to keep only tree-sized objects

print("\n" + "=" * 60)
print("METHOD A: NDVI Threshold Only")
print("=" * 60)

t0 = time.time()

# Compute NDVI
denominator = nir + red
denominator[denominator == 0] = 1e-10
ndvi = (nir - red) / denominator

print(f"NDVI range: [{ndvi.min():.3f}, {ndvi.max():.3f}]")

# Binary threshold
ndvi_mask = (ndvi >= NDVI_THRESHOLD).astype(np.uint8)
print(f"Pixels above NDVI threshold ({NDVI_THRESHOLD}): "
      f"{ndvi_mask.sum():,} / {ndvi.size:,} ({ndvi_mask.mean()*100:.1f}%)")

# Morphological cleanup:
#   - Opening (erosion + dilation) removes isolated pixels / thin noise
#   - Closing (dilation + erosion) fills small gaps within canopies
struct = ndimage.generate_binary_structure(2, 1)   # 4-connected cross kernel
ndvi_mask_clean = ndimage.binary_opening(ndvi_mask, structure=struct, iterations=1).astype(np.uint8)
ndvi_mask_clean = ndimage.binary_closing(ndvi_mask_clean, structure=struct, iterations=1).astype(np.uint8)

# Connected-component labelling — each contiguous blob gets a unique ID
labels_a, n_labels_a = ndimage.label(ndvi_mask_clean)
print(f"Connected components found: {n_labels_a}")

# Filter by area (in m²)
filtered_a = np.zeros_like(ndvi_mask_clean)
kept_a = 0
for label_id in range(1, n_labels_a + 1):
    area = (labels_a == label_id).sum() * pixel_area_m2
    if MIN_TREE_AREA <= area <= MAX_TREE_AREA:
        filtered_a[labels_a == label_id] = 1
        kept_a += 1

elapsed_a = time.time() - t0
area_a = filtered_a.sum() * pixel_area_m2

print(f"After size filter: {kept_a} tree objects")
print(f"Total canopy area: {area_a:,.0f} m^2 ({area_a/10000:.2f} ha)")
print(f"Canopy cover: {area_a / (height * width * pixel_area_m2) * 100:.1f}%")
print(f"Time: {elapsed_a:.1f}s")


# ══════════════════════════════════════════════════════════════════════════════
# METHOD B: SAM Tiled + NDVI Post-Filter
# ══════════════════════════════════════════════════════════════════════════════
#
# Why tiling?
# -----------
# SAM's ViT encoder resizes ALL inputs to 1024x1024. On the full 1672x1636
# image, a tree canopy (~5-10 px) shrinks to ~3-6 px in encoder space — too
# small for SAM to resolve individually. It merges clusters of trees into
# single large blobs.
#
# By processing 512x512 tiles, each tile is UPSCALED to 1024x1024, so a
# 5-pixel tree becomes ~10 pixels — well within SAM's resolving power.
#
# Tile overlap (64 px) prevents trees on tile edges from being cut in half.
# After processing all tiles, we merge overlapping masks with a simple
# pixel-level OR operation.
#
# Then we apply the same NDVI + size filter as Method A, but now SAM has
# given us much better object boundaries (it follows edges of individual
# canopies rather than merging adjacent trees).

print("\n" + "=" * 60)
print("METHOD B: SAM Tiled + NDVI Filter")
print("=" * 60)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading SAM on {device.upper()}...")

sam = sam_model_registry["vit_b"](checkpoint=CHECKPOINT)
sam.to(device)

mask_gen = SamAutomaticMaskGenerator(
    sam,
    points_per_side=32,
    pred_iou_thresh=0.80,
    stability_score_thresh=0.82,
    min_mask_region_area=10,
)

# Build list of tile coordinates with overlap
tiles = []
stride = TILE_SIZE - TILE_OVERLAP
for y0 in range(0, height, stride):
    for x0 in range(0, width, stride):
        y1 = min(y0 + TILE_SIZE, height)
        x1 = min(x0 + TILE_SIZE, width)
        # Skip tiny edge slivers
        if (y1 - y0) < 64 or (x1 - x0) < 64:
            continue
        tiles.append((y0, x0, y1, x1))

print(f"Processing {len(tiles)} tiles ({TILE_SIZE}x{TILE_SIZE}, "
      f"overlap={TILE_OVERLAP}, stride={stride})...")

# Full-image mask accumulator: each pixel stores the segment label (0 = background)
# We use a combined raster and increment segment IDs across tiles
all_masks_raster = np.zeros((height, width), dtype=np.int32)
segment_id = 0
segment_ndvi_means = {}   # segment_id -> mean NDVI
segment_areas_px = {}     # segment_id -> pixel count

t0 = time.time()

for tile_idx, (y0, x0, y1, x1) in enumerate(tiles):
    tile_img = image[y0:y1, x0:x1]
    tile_ndvi = ndvi[y0:y1, x0:x1]

    with torch.inference_mode():
        tile_masks = mask_gen.generate(tile_img)

    for m in tile_masks:
        seg = m["segmentation"]  # (tile_h, tile_w) bool
        mean_ndvi = tile_ndvi[seg].mean()
        area_px = seg.sum()
        area_m2 = area_px * pixel_area_m2

        # Apply NDVI and size filters right away to save memory
        if mean_ndvi < NDVI_THRESHOLD:
            continue
        if area_m2 < MIN_TREE_AREA or area_m2 > MAX_TREE_AREA:
            continue

        segment_id += 1

        # Write this segment into the full-image raster.
        # In overlap zones, later segments overwrite earlier ones — this is
        # acceptable because overlap is small and the latest tile typically
        # has the more complete view of edge objects.
        mask_region = all_masks_raster[y0:y1, x0:x1]
        mask_region[seg] = segment_id

        segment_ndvi_means[segment_id] = round(float(mean_ndvi), 4)
        segment_areas_px[segment_id] = int(area_px)

    print(f"  Tile {tile_idx+1}/{len(tiles)} ({x0},{y0})-({x1},{y1}): "
          f"{len(tile_masks)} SAM segments, {segment_id} total kept so far")

elapsed_b = time.time() - t0
print(f"\nSAM tiling complete in {elapsed_b:.1f}s")
print(f"Total tree segments: {segment_id}")

# Build binary mask from the labelled raster
sam_tree_mask = (all_masks_raster > 0).astype(np.uint8)
area_b = sam_tree_mask.sum() * pixel_area_m2

print(f"Total canopy area: {area_b:,.0f} m^2 ({area_b/10000:.2f} ha)")
print(f"Canopy cover: {area_b / (height * width * pixel_area_m2) * 100:.1f}%")


# ── Convert SAM segments to georeferenced polygons ────────────────────────────
#
# rasterio.features.shapes() vectorises a labelled raster into polygons.
# The affine transform maps pixel (col, row) -> UTM (easting, northing).
# Since CRS is EPSG:32610 (metres), polygon.area gives m² directly.

print("\nVectorising SAM segments to polygons...")

records = []
for geom_dict, value in rasterio.features.shapes(
    all_masks_raster, transform=transform
):
    seg_id = int(value)
    if seg_id == 0:  # background
        continue
    polygon = shape(geom_dict)
    records.append({
        "segment_id": seg_id,
        "area_m2": round(polygon.area, 2),
        "mean_ndvi": segment_ndvi_means.get(seg_id, 0),
        "geometry": polygon,
    })

gdf = gpd.GeoDataFrame(records, crs=crs)
print(f"Created {len(gdf)} polygons")


# ── Save outputs ──────────────────────────────────────────────────────────────

# GeoPackage
gpkg_path = os.path.join(OUTPUT_DIR, "tree_canopies.gpkg")
gdf.to_file(gpkg_path, driver="GPKG")
print(f"\nSaved GeoPackage        -> {gpkg_path}")

# CSV
csv_path = os.path.join(OUTPUT_DIR, "segment_stats.csv")
gdf.drop(columns="geometry").to_csv(csv_path, index=False)
print(f"Saved segment stats CSV -> {csv_path}")

# NDVI-only raster
ndvi_tif = os.path.join(OUTPUT_DIR, "ndvi_only_canopy.tif")
with rasterio.open(ndvi_tif, "w", driver="GTiff",
                   height=height, width=width, count=1,
                   dtype="uint8", crs=crs, transform=transform) as dst:
    dst.write(filtered_a, 1)
print(f"Saved NDVI-only mask    -> {ndvi_tif}")

# SAM+NDVI raster
sam_tif = os.path.join(OUTPUT_DIR, "sam_tiled_canopy.tif")
with rasterio.open(sam_tif, "w", driver="GTiff",
                   height=height, width=width, count=1,
                   dtype="uint8", crs=crs, transform=transform) as dst:
    dst.write(sam_tree_mask, 1)
print(f"Saved SAM+NDVI mask     -> {sam_tif}")


# ══════════════════════════════════════════════════════════════════════════════
# COMPARISON VISUALIZATION
# ══════════════════════════════════════════════════════════════════════════════

print("\nGenerating comparison plots...")

# ── NDVI heatmap ──
fig, ax = plt.subplots(figsize=(10, 10))
im = ax.imshow(ndvi, cmap="RdYlGn", vmin=-0.2, vmax=0.8)
ax.set_title("NDVI  (NIR - Red) / (NIR + Red)", fontsize=13, fontweight="bold")
ax.axis("off")
plt.colorbar(im, ax=ax, shrink=0.7, label="NDVI")
ndvi_path = os.path.join(OUTPUT_DIR, "ndvi.png")
plt.savefig(ndvi_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved NDVI map          -> {ndvi_path}")

# ── 4-panel comparison ──
fig, axes = plt.subplots(2, 2, figsize=(18, 18))

# Panel A: Original RGB
axes[0, 0].imshow(image)
axes[0, 0].set_title("A) Original RGB", fontsize=13, fontweight="bold")
axes[0, 0].axis("off")

# Panel B: NDVI heatmap
im = axes[0, 1].imshow(ndvi, cmap="RdYlGn", vmin=-0.2, vmax=0.8)
axes[0, 1].set_title(f"B) NDVI (threshold = {NDVI_THRESHOLD})", fontsize=13, fontweight="bold")
axes[0, 1].axis("off")
plt.colorbar(im, ax=axes[0, 1], shrink=0.7)

# Panel C: NDVI-only result
axes[1, 0].imshow(image)
overlay_a = np.zeros((*filtered_a.shape, 4), dtype=np.float32)
overlay_a[filtered_a == 1] = [1, 0.2, 0, 0.4]  # orange overlay
axes[1, 0].imshow(overlay_a)
axes[1, 0].set_title(
    f"C) NDVI-Only: {kept_a} objects, {area_a:,.0f} m^2 ({elapsed_a:.1f}s)",
    fontsize=12, fontweight="bold")
axes[1, 0].axis("off")

# Panel D: SAM tiled + NDVI result
axes[1, 1].imshow(image)
overlay_b = np.zeros((*sam_tree_mask.shape, 4), dtype=np.float32)
overlay_b[sam_tree_mask == 1] = [0, 0.8, 1, 0.4]  # cyan overlay
axes[1, 1].imshow(overlay_b)
axes[1, 1].set_title(
    f"D) SAM+NDVI: {segment_id} segments, {area_b:,.0f} m^2 ({elapsed_b:.1f}s)",
    fontsize=12, fontweight="bold")
axes[1, 1].axis("off")

fig.suptitle("Tree Canopy Detection — Method Comparison", fontsize=15, fontweight="bold")
plt.tight_layout()
map_path = os.path.join(OUTPUT_DIR, "comparison_map.png")
plt.savefig(map_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved comparison map    -> {map_path}")

# ── Summary ───────────────────────────────────────────────────────────────────

total_img_m2 = height * width * pixel_area_m2
print(f"\n{'=' * 60}")
print(f"COMPARISON SUMMARY")
print(f"{'=' * 60}")
print(f"{'Metric':<30} {'NDVI-Only':>14} {'SAM+NDVI':>14}")
print(f"{'-'*30} {'-'*14} {'-'*14}")
print(f"{'Tree objects/segments':<30} {kept_a:>14,} {segment_id:>14,}")
print(f"{'Total canopy area (m^2)':<30} {area_a:>14,.0f} {area_b:>14,.0f}")
print(f"{'Canopy cover (%)':<30} {area_a/total_img_m2*100:>13.1f}% {area_b/total_img_m2*100:>13.1f}%")
print(f"{'Processing time (s)':<30} {elapsed_a:>14.1f} {elapsed_b:>14.1f}")
print(f"{'=' * 60}")

print(f"\nAll done! Check {OUTPUT_DIR}/")
