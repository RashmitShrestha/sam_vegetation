# SAM Tree-Canopy Segmentation — Planning & Direction

Working notes for improving `largeSAMGeo.py` and reproducing results across
Davis → Dixon → Woodland, CA.

**Deliverable:** BOTH total canopy cover AND a per-tree inventory (count,
per-crown area, centroid).

---

## 1. Diagnosis — why the current results are rough

Inspection of `samOutput1` confirms the problem is a **task/tool mismatch, not
tuning**:

- **RGB_tree_masked boxes** are whole yards/blocks (1946 m², 2957 m²), not
  crowns. Zeroing non-tree pixels hands SAM green speckle on black, so it
  segments the black/green *boundaries* — arbitrary rectangles.
- **NDVI view → 2 instances.** A stretched scalar index has no photographic
  texture, so SAM returns basically one blob. Scalar-view inputs don't work.
- **tree_mask.png** is salt-and-pepper vegetation *fragments*, not discrete
  crown objects — nothing downstream can grab a crown.

**Root cause (the mechanism):** SAM resizes the long side to 1024 px and uses a
**ViT-B / patch size 16**, with a 256×256 mask decoder. At NAIP ~1 m/px a 6 m
crown is ~6 px — a fraction of one patch. Objects must span *many* patches to be
segmentable. So `SamAutomaticMaskGenerator` (AMG) cannot resolve individual
crowns at this GSD, and masked / scalar inputs are outside SAM's training
distribution.

Rule of thumb: SAM's automatic mode works on crowns at ~30+ px, i.e. imagery
≤0.3 m/px. NAIP at ~1 m/px is below that.

---

## 2. Answers to the four questions

### Q1 — Can I modify SAM itself to ingest RGBN (4-channel / NIR)?

**Technically yes, practically no.** The channel count lives in
`segment_anything/modeling/image_encoder.py` → `PatchEmbed` uses
`nn.Conv2d(in_chans=3, embed_dim, kernel_size=16, stride=16)`. Change
`in_chans=3→4` and you have a 4-channel SAM.

But: the pretrained checkpoint's patch-embed weights are 3-channel; a 4th
channel is randomly initialized, and the *entire* encoder was trained on RGB
natural photos. Making it useful requires fine-tuning on labeled tree masks —
which we don't have. Not worth it.

**Standard, effective pattern instead:** use NIR *outside* SAM (NDVI for
vegetation gating + prompt generation) and feed SAM ordinary 3-channel RGB.

If a natively-multispectral model is ever wanted, the right tools are
remote-sensing foundation models — **Prithvi-EO, Clay, Scale-MAE, SatMAE** — or
the **`opengeos/segment-geospatial` (samgeo)** wrapper, not a hacked SAM.

### Q2 — Is SAM appropriate at this resolution? Can I "make it look like what SAM expects"?

Not in automatic mode at 1 m/px (see mechanism above).

- **Super-resolution (Real-ESRGAN etc.) won't save it.** Upscaling adds no real
  information — it interpolates or *hallucinates* texture and can invent false
  crown boundaries. Weak lever.
- Real options: (a) get higher-res imagery (≤0.3 m), (b) change the task to
  canopy-cover mask (NDVI already gives this — SAM adds nothing), or (c) stop
  using AMG and **drive SAM with prompts** — one point/box per tree from a real
  tree detector. Prompted `SamPredictor` is the single biggest lever regardless
  of imagery.

### Q3 — Two-source idea: NAIP-NIR for boxes → high-res RGB for segmentation?

**Good instinct, known cross-sensor pattern.** Refined:

1. NAIP NIR → NDVI → find *where* vegetation is → derive per-tree **seeds**
   (distance-transform peaks / local maxima) → convert to point/box **prompts**.
2. Co-register a higher-res RGB source, run `SamPredictor` with those prompts →
   crisp crown mask → area + centroid.

Two make-or-break caveats:
- **Co-registration is the hard part.** Both rasters must be orthorectified to
  the same CRS/grid and aligned to ≤1 px (reproject + phase-correlation fine
  align), or a NAIP-derived box lands on the wrong tree.
- **Date/phenology mismatch** (leaf-on vs off, growth, shadows) between sources
  adds error.

Higher-res RGB sources: NAIP is now 0.6 m in many CA counties; finer =
Esri/Google/Bing World Imagery (~0.3 m), Maxar/Planet SkySat (~0.3–0.5 m), or
state/county aerial (0.15–0.3 m).

### Q4 — Other improvements + reproducibility for Dixon/Woodland

- **No ground truth = can't measure "rough." Priority #1.** Use an existing
  inventory (see Data section) or hand-label ~30–50 crowns, then score IoU /
  count precision-recall / area error. Stop tuning blind.
- **LiDAR → CHM is the gold standard for individual crowns.** Canopy Height
  Model + local-maxima + marker-controlled watershed beats SAM for counting and
  is fully reproducible. Central Valley (Yolo/Solano) has 3DEP coverage.
- **DeepForest** — pretrained RGB crown detector (works on NAIP-like imagery),
  gives per-tree boxes out of the box; can replace the NDVI+TGDI+SAM front-end,
  optionally with SAM refining each box.
- **Reproducibility:** config-driven per city; pipeline as pure functions over
  `(rgb, nir[, chm])`; replace absolute `NDVI_TREE_THR=0.35` with per-scene
  **Otsu** (0.35 drifts with date/atmosphere). TGDI split is already
  scene-relative (good). Same NAIP acquisition date across cities helps.

---

## 3. Recommended plan — two tracks + eval harness + refactor

Stop using `SamAutomaticMaskGenerator` entirely. Split the two deliverables.

### Track A — Total canopy cover (no SAM)
Robust, reproducible half of the deliverable.
- Per-scene **Otsu NDVI** threshold (replaces absolute 0.35).
- Tree-vs-grass: keep **TGDI** split; where a CHM exists, gate by height
  (>~2–3 m) — cleanest separator.
- Output: canopy-cover raster + total m² + % cover per city.
- Reuse existing `compute_ndvi`, `compute_tgdi`, `build_tree_mask` in
  `largeSAMGeo.py`; make NDVI Otsu-based; emit a cover map, not a SAM input.

### Track B — Per-tree inventory (pick engine by available data)
1. **LiDAR CHM (best)** — CHM from 3DEP point cloud → local-maxima +
   marker-controlled watershed. Gold standard, reproducible.
2. **High-res RGB (~0.3 m) + prompted SAM** — the two-source approach:
   NAIP NDVI seeds → prompts → co-registered high-res RGB → `SamPredictor`.
3. **NAIP-only fallback** — **DeepForest** boxes; optionally refine with
   `SamPredictor`. Manage expectations at 1 m/px.

All three replace AMG with watershed or **prompted** SAM (one mask per known
tree).

### Evaluation harness (build FIRST)
- Get/label tree points for one Davis tile.
- Scoring: **count precision/recall/F1** (nearest-centroid match), **matched IoU**
  where polygons exist, **total-area error** vs Track A.
- Yardstick for tuning Davis + validating Dixon/Woodland.

### Reproducibility refactor
- `CITIES = {davis, dixon, woodland}` config of paths/CRS/thresholds.
- Consolidate stray scripts (`geoSAM.py`, `clgeoSAM*.py`, `largeSAMGeo.py`):
  evolve `largeSAMGeo.py` into the cover + eval core; add `crowns.py` for
  Track B. No big-bang rewrite.

### Proposed files
| File | Role |
|------|------|
| `largeSAMGeo.py` (refactor) | Otsu NDVI, drop AMG/scalar-view SAM, emit canopy-cover raster + stats (Track A); city config |
| `crowns.py` (new) | Track B: seed gen + `SamPredictor` and/or CHM watershed and/or DeepForest → per-tree GeoJSON (centroid + area_m²) |
| `evaluate.py` (new) | Load ground truth, compute count P/R/F1, IoU, area error → metrics report |
| `config.py` (new) | Per-city paths, CRS, thresholds |

---

## 4. Data to acquire (resolves the "unsure" item)

- **LiDAR (CHM):** Dixon/Solano = **2022–2023 USGS 3DEP, 0.35 m NPS** + 1 m DEM
  (confirmed). Check Davis/Woodland (Yolo) in USGS **LidarExplorer** /
  **The National Map** (free, no account).
- **High-res RGB (~0.3 m):** Esri/Google/Bing World Imagery (samgeo
  `tms_to_geotiff` can pull a tile), Maxar/Planet, or county aerial.
- **Ground truth:** City of Davis **2018 public-ROW tree inventory**
  (maps.cityofdavis.org) and USDA **"Raw urban street-tree inventory for 49 CA
  cities"** (Ag Data Commons) — likely removes most hand-labeling; hand-label a
  few crowns only for IoU.

### Sources
- USGS 3DEP — https://www.usgs.gov/3d-elevation-program
- Solano County LiDAR (NOAA InPort) — https://www.fisheries.noaa.gov/inport/item/74845
- City of Davis GIS — https://maps.cityofdavis.org/
- USDA 49-city street-tree inventory — https://data.nal.usda.gov/dataset/raw-urban-street-tree-inventory-data-49-california-cities

---

## 5. Verification

- **Track A:** overlay canopy-cover raster on NAIP RGB (Davis tile); sanity-check
  % cover against known Davis canopy figures.
- **Track B:** run on Davis tile, overlay crown polygons/centroids, run
  `evaluate.py` vs inventory — hit count-F1 / area-error targets before Dixon &
  Woodland.
- **Reproducibility:** run the same config unchanged on Dixon and Woodland;
  confirm no Davis-specific constants leaked (Otsu, not fixed NDVI).
