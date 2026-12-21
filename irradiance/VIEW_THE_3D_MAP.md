# See the 3D map on your own machine

The interactive map of Cedar River R1 — 766 buildings with five layers painted
on the real roofs: **sunlight, wetness, driving rain, moss risk and PV yield**,
with trees and terrain included.

The scene files are **not in this repo**: the GLB is 39 MB and it derives from
the digital-cousin scene, which carries a no-redistribution licence on its
imagery. You already have that data, so you build it locally. Six steps, about
2 hours of which 2 h 5 m is the solver running by itself.

---

### 1. Get this repo

```bash
git clone https://github.com/AdityaMelonReturns/3D-modeling.git
cd 3D-modeling/irradiance
```

### 2. Install the dependencies

```bash
pip install -r requirements.txt -r requirements-city.txt
```

`embreex` is the one that matters — it is Intel's ray tracer. Without it the
occlusion falls back to pure NumPy and the run goes from 2 hours to roughly a
day.

### 3. Drop the R1 scene in

From the digital-cousin build for AOI **R1**, copy three files into
`irradiance/data/`:

```
irradiance/data/scene.glb      the LoD2 buildings + terrain
irradiance/data/scene.json     per-building metadata (address, year, centre lat/lon)
irradiance/data/trees.json     the 6,564 lidar tree crowns
```

Nothing else is needed — no orthophotos, no point clouds.

### 4. Run the solver (~2 h, CPU, no GPU)

```bash
cd city
python rf_solve.py --patch 2.5 --buildings all --roofs-only
```

It pulls one year of weather for the scene centre (PVGIS + Open-Meteo), cuts
every roof into 2.5 m patches, and ray-traces each one against 50,400 building
faces, 1.27M terrain faces and 6,564 trees.

The weather is fetched once and cached in `irradiance/cache/`, so re-runs do not
touch the network. If PVGIS is blocked on your network — it sits behind a
certificate some corporate proxies will not verify — run it once from anywhere
that works and copy the two CSVs from `cache/` across.

Writes to `irradiance/city/results/`: `R1_patches.csv`, `R1_surfaces.csv`,
`R1_by_building.csv`.

*Want to check it works first?* `--buildings 0:20` does twenty houses in about
three minutes.

### 5. Paint the 3D scene

```bash
python rf_glb.py
```

Writes into `irradiance/city/results/`:

```
R1_scene.glb     terrain, 766 buildings, 6,564 trees      39 MB, loaded once
R1_layers.bin    one uint16 per roof face per layer      171 KB, 5 layers
R1_layers.json   scale, units, colour ramp, note per layer
R1_roofs.json    click-to-inspect record per roof plane
R1_derived.csv   one row per plane: corrected means + every index
R1_neighbourhood.png   the five layers as a flat map
index.html       the viewer
```

The geometry and the field are separate on purpose: switching layer in the
viewer repaints a buffer that is already in memory instead of downloading
another 39 MB scene.

### 6. Open it

```bash
cd results
python -m http.server 8777
```

Then open **http://127.0.0.1:8777/index.html** in Chrome.

> It has to be served over http, not opened as a `file://` path — browsers block
> the GLB fetch otherwise, and you get a black screen.

---

## The other 3D page: five houses, one year of weather

There is a second, much smaller 3D page that needs **no scene data and no
two-hour solve** — a good one to look at first. It is the write-up of the
five-house comparison (one building, five sets of surroundings), and it runs
off a 14 KB JSON file that is produced in about eight minutes:

```bash
cd engine/v3 && python run_scenarios.py     # ~8 min, writes the JSON
cd ../..      && python -m http.server 8778 # serve the irradiance folder
```

Then open **http://127.0.0.1:8778/research_desk/sun-rain-five-houses.html**.

Drag to orbit, scroll to zoom. The buttons switch between the five houses;
**Colour** cycles the surfaces through wetness, sunlight, moss rate and mould
index; **June / March / December** swaps the sun to that date's real path for
47.5°N, and the shadows follow it.

Everything coloured on that page is a solved number, not an illustration — the
roof pitch is taken from the same eave depth the solver used, so scenario C's
deeper overhang really is the shallower roof you see.

---

## What you are looking at

Five layers, switched with the buttons or keys **1–5**:

| Layer | Reading it |
|---|---|
| **Annual sunlight** | bright = most sun. South-facing slopes win. 411–1,301 kWh/m²/yr. |
| **Time of wetness** | red = stays wet, green = dries between storms. 2,564–3,507 h/yr. |
| **Driving rain** | what actually lands on the plane: free fall plus the wind-driven part. |
| **Moss & algae risk** | wet **and** shaded. Absolute 0–1 scale, so it means the same thing in any neighbourhood. |
| **Solar PV yield** | whole-plane generation in kWh/yr. Big sunny planes win twice. |

| | |
|---|---|
| **Trees / Terrain / Walls** | toggles. They were always in the physics — the buttons only hide the drawing. |
| **Click a roof** | address, pitch, azimuth, area, then everything measured and everything predicted for that plane. |
| **Double-click anything** | flies to it *and moves the pivot*, so you can then orbit around that house rather than around the neighbourhood. |
| **Scroll / right-drag** | zooms toward the cursor · pans across the map. **F** or **R** fits everything. |
| **Grey roofs** | no valid patch: that facet is buried inside an overlapping LoD2 solid. The legend says how many. |

The colour scales span the **real** range of the data, not 0 to the maximum.
That matters: 6.9% of patches are buried inside overlapping LoD2 solids and
record zeros, and including them used to anchor every scale at zero and render
the whole neighbourhood red.

## Putting it in the digital-cousin viewer instead

`R1_scene.glb` keeps the original node layout (`terrain`, `roofs`, `walls`,
plus a `trees` node). Drop it in as `viewer/public/<AOI>/scene.glb` and the
existing viewer renders it with the irradiance colours in place of the
orthophoto texture. It ships painted with the sunlight layer; the other four
live in `R1_layers.bin` and need this viewer to read them.
