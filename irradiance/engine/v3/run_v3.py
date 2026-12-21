"""v3 runner: sun, rain and time-of-wetness on one scene.

    python run_v3.py [--spec ../data/scene_v3.json] [--patch 0.35]

Outputs to v3/results/tables/:
    v3_surfaces.csv   one row per surface, including hours wet per year
    v3_patches.csv    per-patch fields, including hours wet
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V2SRC = HERE.parent / "v1_v2"
for p in (str(V2SRC), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import scene as SC                      # noqa: E402  (v2 geometry, unchanged)
import canopy                           # noqa: E402
import moisture                         # noqa: E402
import biogrowth                        # noqa: E402
import weather3                         # noqa: E402
from solver3 import solve_surface, summarise   # noqa: E402

RESULTS = HERE.parent / "results"
TABLES = RESULTS / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def build_scene(spec: dict):
    """Scene plus a transmittance schedule for every occluder group."""
    s = SC.Scene(spec.get("name", "scene"))
    b = spec["building"]
    fp = b.get("footprint")
    if fp is None:
        s.add(SC.rect_building("house", tuple(b.get("centre", (0, 0))),
                               b["length"], b["width"], b["eave_height"],
                               b["ridge_height"], b["ridge_azimuth"],
                               eave_depth=b.get("eave_depth", 0.5)))
    else:
        s.add(SC.from_footprint("house", fp, b["eave_height"], b.get("ridge_height"),
                                roof=b.get("roof", "gable"),
                                ridge_azimuth=b.get("ridge_azimuth"),
                                eave_depth=b.get("eave_depth", 0.5)))
    for a in spec.get("awnings", []):
        s.add(SC.awning(a["id"], a["anchor"], a["azimuth"], a["width"],
                        a["depth"], tilt=a.get("tilt", 10.0)))
    for p in spec.get("porches", []):
        s.add(SC.porch_roof(p["id"], p["corner"], p["azimuth"], p["width"],
                            p["depth"], p["height"], tilt=p.get("tilt", 5.0)))
    for d in spec.get("dormers", []):
        s.add(SC.dormer(d["id"], d["centre"], d["azimuth"], d["width"],
                        d["height"], d["depth"], d["base_z"]))
    for c in spec.get("chimneys", []):
        s.add(SC.chimney(c["id"], c["centre"], c["size"], c["top_z"]))
    for nb in spec.get("neighbours", []):
        s.add(SC.neighbour(nb["id"], nb["footprint"], nb["height"]))

    # trees carry a seasonal profile, so they stay out of the merged opaque mesh
    tree_specs = []
    for t in spec.get("trees", []):
        prof = t.get("profile", "deciduous")
        tm = canopy.monthly_transmittance(prof, t_leaf=t.get("t_leaf"),
                                          t_bare=t.get("t_bare"))
        s.add(SC.vegetation(t["id"], t["position"], t["height"],
                            t["canopy_radius"], transmittance=float(tm.mean())))
        tree_specs.append((t["id"], prof, tm))
    s.add(SC.ground(size=spec.get("ground_size", 200.0)))
    return s, tree_specs


def occluders_with_season(s, tree_specs):
    """Attach the monthly transmittance arrays to the right occluder groups."""
    occ = s.occluders()
    out, ti = [], 0
    for geom, tr in occ:
        if tr == 0.0:
            out.append((geom, np.zeros(12)))         # opaque all year
        else:
            out.append((geom, tree_specs[ti][2]))    # the matching canopy curve
            ti += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(HERE / "scene_v3.json"))
    ap.add_argument("--patch", type=float, default=0.35)
    ap.add_argument("--tag", default="v3")
    ap.add_argument("--no-biology", action="store_true",
                    help="skip the mould and moss models (faster)")
    a = ap.parse_args()

    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    print(f"=== {spec.get('name','scene')} — v3 ===")

    s, tree_specs = build_scene(spec)
    print(s.summary())
    if tree_specs:
        print("\n  canopy schedules (monthly transmittance):")
        for tid, prof, tm in tree_specs:
            print(f"    {tid:14s} {prof:10s} {canopy.describe(prof)}")

    surfaces = s.surfaces(a.patch)
    occ = occluders_with_season(s, tree_specs)
    gm = s.ground_mesh()
    n_patch = sum(len(x.patches) for x in surfaces)
    print(f"\n  {len(surfaces)} surfaces, {n_patch} patches of {a.patch} m")

    site = spec.get("site", {})
    wx = weather3.load(site.get("lat", 47.2089), site.get("lon", -123.1094),
                       site.get("tz", "Etc/GMT+8"), site.get("alt", 45),
                       spec.get("year", 2023))
    print(f"  weather: {wx.source}")
    print(f"  rainfall {wx.rain_mm.sum():.0f} mm over "
          f"{(wx.rain_mm > 0.05).sum()} wet hours | mean wind {wx.wind_speed.mean():.1f} m/s"
          f" | mean RH {wx.rel_humidity.mean():.0f}%\n")

    rows, prows = [], []
    t0 = time.time()
    for su in surfaces:
        r = solve_surface(su, wx, occ, ground_mesh=gm, keep_hourly=True)
        mo = moisture.time_of_wetness(
            r["rain_hourly"], r["poa_hourly"], wx.temp_air,
            wx.rel_humidity, wx.wind_speed, r["svf"],
            biology=not a.no_biology)
        row = summarise(r, mo)
        rows.append(row)
        xyz = r["patch_xyz"]
        prows.append(pd.DataFrame({
            "surface": r["label"], "kind": r["kind"],
            "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
            "kwh_m2": r["kwh_patch"], "wdr_l_m2": r["wdr_patch"],
            "hours_wet": mo["hours_wet"],
            "longest_wet_spell": mo["longest_wet_spell"],
            "svf": r["svf"], "patch_area": r["patch_area"],
            **({} if a.no_biology else {
                "mould_peak": mo["mould_peak"],
                "moss_carbon_yr": mo["moss_carbon_yr"],
                "moss_years_est": mo["moss_years_est"],
                "overcool_h": mo["overcool_h"]})}))
        print(f"    {row['surface']:18s} az {row['azimuth_deg']:6.1f} | "
              f"sun {row['kwh_m2_mean']:6.0f} kWh/m2 | rain {row['wdr_mean']:6.1f} l/m2 | "
              f"WET {row['hours_wet_mean']:5d} h/yr (max {row['hours_wet_max']:5d}, "
              f"longest spell {row['longest_wet_spell_h']:4d} h)")
        if not a.no_biology:
            w = np.full(r["n_patches"], r["patch_area"])
            print(f"      {'':18s} mould peak {np.average(mo['mould_peak'], weights=w):4.2f}"
                  f" ({biogrowth.mould_band(float(np.average(mo['mould_peak'], weights=w)))})"
                  f" | moss {np.average(mo['moss_carbon_yr'], weights=w):5.0f}/yr"
                  f" | overcooled {np.average(mo['overcool_h'], weights=w):5.0f} h")
        del r, mo

    df = pd.DataFrame(rows)
    patches = pd.concat(prows, ignore_index=True)
    df.to_csv(TABLES / f"{a.tag}_surfaces.csv", index=False)
    patches.to_csv(TABLES / f"{a.tag}_patches.csv", index=False)

    env = df[df["kind"].isin(["wall", "gable", "roof"])]
    aw = env.area_m2
    print(f"\n  solved in {time.time() - t0:.0f}s")
    print(f"  envelope: sun {float((env.kwh_m2_mean*aw).sum()/aw.sum()):.0f} kWh/m2/yr"
          f" | rain {float((env.wdr_mean*aw).sum()/aw.sum()):.0f} l/m2/yr"
          f" | wet {float((env.hours_wet_mean*aw).sum()/aw.sum()):.0f} h/yr")

    print("\n  TIME OF WETNESS — the surfaces that stay wet longest")
    top = df.sort_values("hours_wet_mean", ascending=False).head(5)
    for _, r in top.iterrows():
        cls = moisture.wetness_class(r.hours_wet_mean)
        print(f"    {r.surface:18s} az {r.azimuth_deg:6.1f}  "
              f"{int(r.hours_wet_mean):5d} h/yr  ({cls}), "
              f"longest unbroken spell {int(r.longest_wet_spell_h)} h")
    print(f"\n-> {(TABLES / f'{a.tag}_surfaces.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
