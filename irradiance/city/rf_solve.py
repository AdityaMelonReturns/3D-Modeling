"""Irradiance and wetness on the Cedar River (R1) neighbourhood.

    python rf_solve.py --patch 2.0 --buildings all

What is different from the House 1 runs
---------------------------------------
Geometry is **measured, not assumed**. 766 LoD2.2 buildings reconstructed by
Roofer from 3DEP lidar, 6,564 trees from the lidar canopy model, and a 1.27M
face terrain. Nothing here is a parametric box, and nothing is a guess about
eave depth or compass heading -- which were the two largest uncertainties in
every House 1 number.

The ray engine changes with it. The brute-force intersector that suited a
24-triangle house cannot carry 1.3M faces, so occlusion runs through Embree's
BVH (~4.4M rays/s here, vs ~175k before). Trees stay analytic ellipsoids: a
closed-form quadratic still beats a BVH for 6,564 of them.

Everything else -- Perez sky over 145 patches, monthly canopy transmittance,
free-fall plus wind-driven rain, Penman drying -- is the v3 physics unchanged.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "engine" / "v3"
V2 = HERE.parent / "engine" / "v1_v2"
for p in (str(V2), str(V3), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import rf_scene                                     # noqa: E402
import _inputs                                      # noqa: E402
import canopy                                       # noqa: E402
import moisture                                     # noqa: E402
import weather3                                     # noqa: E402
import raytrace                                     # noqa: E402
from solver3 import solve_surface, summarise        # noqa: E402

RESULTS = HERE / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


class Embree:
    """BVH-backed occluder, so the solver can take a million-face scene.

    Presents the same `.intersect(origins, directions)` surface as the
    analytic Ellipsoid, so raytrace.occlude() can dispatch on it without the
    solver knowing which kind of geometry it is holding.
    """

    def __init__(self, mesh: trimesh.Trimesh):
        from trimesh.ray import ray_pyembree
        self.mesh = mesh
        self.eng = ray_pyembree.RayMeshIntersector(mesh)

    def intersect(self, origins, directions, t_min=1e-4):
        o = np.asarray(origins, dtype=np.float64)
        d = np.asarray(directions, dtype=np.float64)
        # nudge off the surface so a patch does not hit the face it sits on
        return self.eng.intersects_any(o + d * 1e-3, d)


def _patch_occlude(origins, directions, occluder, **kw):
    if isinstance(occluder, (Embree, raytrace.Ellipsoid)):
        return occluder.intersect(origins, directions)
    return raytrace.any_hit(origins, directions, occluder, **kw)


raytrace.occlude = _patch_occlude          # solver3 imported it by name
import solver3                             # noqa: E402
solver3.occlude = _patch_occlude



# ---------------------------------------------------------------------------
# Parallel solve
#
# The loop over buildings is embarrassingly parallel -- each building reads the
# shared occluder BVHs and writes only its own rows -- and the solver is
# otherwise entirely serial on one core. Everything here is CPU work: Embree is
# Intel's CPU ray tracer with no CUDA path, and the rest is numpy, so cores are
# the only thing that makes this faster. A GPU does nothing for it.
#
# On Linux a worker inherits the parent's BVHs through fork, so startup is
# free. On Windows, spawn means each worker rebuilds them -- about a minute,
# paid once per worker and amortised over the run. Memory is roughly 300 MB a
# worker, so --workers should stay under (RAM_GB * 3) as well as under the
# core count.
# ---------------------------------------------------------------------------
_CTX = {}


def _build_context(a):
    """Scene, occluder BVHs and weather. Called once per process."""
    rf = rf_scene.load()
    built = trimesh.util.concatenate([rf.roof_mesh, rf.wall_mesh])
    occ = [(Embree(built), np.zeros(12)), (Embree(rf.terrain), np.zeros(12))]

    tm = canopy.monthly_transmittance
    groups = {"c": ("evergreen", []), "d": ("deciduous", [])}
    unit = trimesh.creation.icosphere(subdivisions=1)
    for ell, _, meta in rf_scene.tree_occluders(rf):
        crown = unit.copy()
        crown.apply_scale(ell.radii)
        crown.apply_translation(ell.centre)
        groups.get(meta.get("k", "d"), groups["d"])[1].append(crown)
    for k, (profile, crowns) in groups.items():
        if crowns:
            occ.append((Embree(trimesh.util.concatenate(crowns)), tm(profile)))

    wx = weather3.load(rf.lat, rf.lon, "Etc/GMT+8", 30, a.year)
    return rf, occ, wx


def _worker_init(a):
    _CTX["v"] = _build_context(a)
    _CTX["a"] = a


def _solve_buildings(rf, occ, wx, bids, a, progress=None):
    """Solve a list of buildings. Returns (surface rows, patch frames)."""
    rows, prows = [], []
    done = 0
    for b in bids:
        surfs = rf_scene.building_surfaces(rf, b, patch_step=a.patch)
        if a.roofs_only:
            surfs = [s for s in surfs if s.kind == "roof"]
        if not surfs:
            continue
        meta = rf.buildings[b]
        for s in surfs:
            r = solve_surface(s, wx, occ, ground_mesh=None, keep_hourly=True)
            mo = moisture.time_of_wetness(r["rain_hourly"], r["poa_hourly"],
                                          wx.temp_air, wx.rel_humidity,
                                          wx.wind_speed, r["svf"],
                                          biology=not a.no_biology)
            row = summarise(r, mo)
            row.update(bid=b, address=str(meta.get("address", "")).strip(),
                       lod=meta.get("lod"), year_built=meta.get("year_built"))
            rows.append(row)
            xyz = r["patch_xyz"]
            prows.append(pd.DataFrame({
                "bid": b, "surface": r["label"], "kind": r["kind"],
                "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
                "kwh_m2": r["kwh_patch"], "wdr_l_m2": r["wdr_patch"],
                "hours_wet": mo["hours_wet"], "svf": r["svf"],
                "patch_area": r["patch_area"],
                **({} if a.no_biology else {
                    "mould_peak": mo["mould_peak"],
                    "moss_carbon_yr": mo["moss_carbon_yr"]})}))
            del r, mo
        done += 1
        if progress is not None:
            progress(done, len(rows))
    return rows, prows


def _solve_chunk(bids):
    """Entry point in a worker process."""
    rf, occ, wx = _CTX["v"]
    return _solve_buildings(rf, occ, wx, bids, _CTX["a"])


@_inputs.guard
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", type=float, default=2.0, help="patch size, metres")
    ap.add_argument("--buildings", default="all",
                    help="'all', a count like '60', or comma-separated ids")
    ap.add_argument("--roofs-only", action="store_true")
    ap.add_argument("--no-biology", action="store_true",
                    help="skip the mould and moss models (much faster)")
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--tag", default="R1")
    ap.add_argument("--workers", type=int, default=1,
                    help="processes to split the buildings over. CPU cores are "
                         "the only thing that speeds this up; a GPU does not "
                         "help, Embree is a CPU ray tracer. Budget ~300 MB per "
                         "worker.")
    a = ap.parse_args()

    _inputs.require_scene(rf_scene.DATA)
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("=== Cedar River (R1) — irradiance on measured LoD2 geometry ===\n")
    t0 = time.time()
    rf = rf_scene.load()
    print(rf_scene.summary(rf))

    # ---------------------------------------------------------------- which
    n_b = len(rf.buildings)
    if a.buildings == "all":
        bids = list(range(n_b))
    elif a.buildings.isdigit():
        # the n buildings with the most roof detail -- the LoD2.2 ones
        import collections
        cnt = collections.Counter(rf.roof_bid)
        bids = [b for b, _ in cnt.most_common(int(a.buildings))]
    else:
        bids = [int(x) for x in a.buildings.split(",")]
    print(f"\n  solving {len(bids)} buildings at {a.patch} m patches")

    # ------------------------------------------------------------ occluders
    t = time.time()
    built = trimesh.util.concatenate([rf.roof_mesh, rf.wall_mesh])
    occ = [(Embree(built), np.zeros(12)), (Embree(rf.terrain), np.zeros(12))]

    # Trees go into their own BVHs, one per transmittance class -- NOT as
    # thousands of analytic ellipsoids. The closed-form test is O(rays x trees)
    # however it is batched, which at 6,564 crowns dominates everything else.
    # Low-poly crowns in a BVH turn that into a log-time query.
    tm = canopy.monthly_transmittance
    groups = {"c": ("evergreen", []), "d": ("deciduous", [])}
    unit = trimesh.creation.icosphere(subdivisions=1)          # 80 faces
    for ell, _, meta in rf_scene.tree_occluders(rf):
        crown = unit.copy()
        crown.apply_scale(ell.radii)
        crown.apply_translation(ell.centre)
        groups.get(meta.get("k", "d"), groups["d"])[1].append(crown)
    n_tree = 0
    for k, (profile, crowns) in groups.items():
        if not crowns:
            continue
        mesh = trimesh.util.concatenate(crowns)
        occ.append((Embree(mesh), tm(profile)))
        n_tree += len(crowns)
        print(f"  {profile:10s} crowns {len(crowns):5d} -> {len(mesh.faces):,} faces")
    print(f"  occluders: {len(built.faces):,} building faces + "
          f"{len(rf.terrain.faces):,} terrain + {n_tree} trees "
          f"({time.time() - t:.1f}s to build BVHs)")

    # -------------------------------------------------------------- weather
    wx = weather3.load(rf.lat, rf.lon, "Etc/GMT+8", 30, a.year)
    print(f"  weather: {wx.source}")
    print(f"  {wx.rain_mm.sum():.0f} mm rain over {(wx.rain_mm>0.05).sum()} wet hours, "
          f"mean wind {wx.wind_speed.mean():.1f} m/s\n")

    # ---------------------------------------------------------------- solve
    t = time.time()
    n_work = max(1, int(a.workers))

    if n_work == 1:
        def progress(done, n_rows):
            if done % 25 == 0 or done == len(bids):
                el = time.time() - t
                print(f"    {done:4d}/{len(bids)} buildings  {n_rows:6d} surfaces  "
                      f"{el:6.0f}s  ({el / max(done,1):.2f}s each)")
        rows, prows = _solve_buildings(rf, occ, wx, bids, a, progress)
    else:
        # Round-robin rather than contiguous blocks: buildings vary a lot in
        # size, and neighbouring ids are often the same sort of building, so
        # contiguous slices finish at very different times.
        shares = [bids[i::n_work] for i in range(n_work)]
        print(f"    {n_work} workers, {min(len(x) for x in shares)}"
              f"-{max(len(x) for x in shares)} buildings each"
              f" (each rebuilds its own BVHs first)")
        rows, prows = [], []
        with cf.ProcessPoolExecutor(max_workers=n_work,
                                    initializer=_worker_init,
                                    initargs=(a,)) as pool:
            futures = {pool.submit(_solve_chunk, sh): i
                       for i, sh in enumerate(shares)}
            for n, fut in enumerate(cf.as_completed(futures), 1):
                r_rows, r_prows = fut.result()
                rows += r_rows
                prows += r_prows
                el = time.time() - t
                print(f"    worker {futures[fut]} done "
                      f"({n}/{n_work})  {len(rows):6d} surfaces  {el:6.0f}s")
        # worker order is nondeterministic; sort so the CSV is reproducible
        order = sorted(range(len(rows)),
                       key=lambda i: (rows[i]["bid"], rows[i]["surface"]))
        rows = [rows[i] for i in order]
        prows = [prows[i] for i in order]

    done = len({r["bid"] for r in rows})
    df = pd.DataFrame(rows)
    patches = pd.concat(prows, ignore_index=True)
    df.to_csv(RESULTS / f"{a.tag}_surfaces.csv", index=False)
    patches.to_csv(RESULTS / f"{a.tag}_patches.csv", index=False)

    # -------------------------------------------------------------- summary
    roofs = df[df.kind == "roof"]
    w = roofs.area_m2
    print(f"\n  solved {len(df)} surfaces on {done} buildings in {time.time()-t0:.0f}s")
    print(f"  {len(patches):,} patches of {a.patch} m\n")
    print("  ROOFS, area-weighted across the neighbourhood:")
    print(f"    sun   {float((roofs.kwh_m2_mean*w).sum()/w.sum()):7.0f} kWh/m2/yr")
    print(f"    rain  {float((roofs.wdr_mean*w).sum()/w.sum()):7.0f} l/m2/yr")
    print(f"    wet   {float((roofs.hours_wet_mean*w).sum()/w.sum()):7.0f} h/yr")
    print(f"\n  sun across all roof patches: {patches[patches.kind=='roof'].kwh_m2.min():.0f}"
          f" to {patches[patches.kind=='roof'].kwh_m2.max():.0f} kWh/m2/yr")

    r = df[df.kind == "roof"]
    by = (r.assign(_s=r.kwh_m2_mean * r.area_m2, _w=r.hours_wet_mean * r.area_m2)
            .groupby("bid")
            .agg(address=("address", "first"), roof_m2=("area_m2", "sum"),
                 _s=("_s", "sum"), _w=("_w", "sum")))
    by["sun"] = by._s / by.roof_m2
    by["wet_h"] = by._w / by.roof_m2
    by = by.drop(columns=["_s", "_w"]).dropna()
    by.to_csv(RESULTS / f"{a.tag}_by_building.csv")

    print("\n  SUNNIEST ROOFS (best solar candidates)")
    for bid, r in by.nlargest(5, "sun").iterrows():
        print(f"    b{bid:04d} {r.address[:34]:34s} {r.sun:6.0f} kWh/m2/yr  {r.roof_m2:6.0f} m2")
    print("\n  WETTEST ROOFS (longest time of wetness)")
    for bid, r in by.nlargest(5, "wet_h").iterrows():
        print(f"    b{bid:04d} {r.address[:34]:34s} {int(r.wet_h):6d} h/yr      "
              f"sun {r.sun:5.0f}")
    print(f"\n-> {RESULTS / f'{a.tag}_surfaces.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
