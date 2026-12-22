"""Run the five controlled houses and write the comparison.

    python run_scenarios.py [--patch 0.35] [--only A,B]

Writes to engine/results/scenarios/:
    scenario_surfaces.csv   one row per surface per scenario
    scenario_patches.csv    one row per patch per scenario
    scenario_summary.csv    one row per scenario: the headline deltas
    scenario_scene.json     geometry + per-surface results for the 3D viewer

Everything is solved with the same weather year and the same house, so the
columns are directly comparable and a difference between two rows is caused by
the surroundings alone.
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

import biogrowth                                   # noqa: E402
import moisture                                    # noqa: E402
import scenarios                                   # noqa: E402
import weather3                                    # noqa: E402
from run_v3 import build_scene, occluders_with_season   # noqa: E402
from solver3 import solve_surface, summarise       # noqa: E402

OUT = HERE.parent / "results" / "scenarios"


def solve(spec, patch, wx):
    """One scenario, all surfaces, with the biological models stepped inline."""
    s, tree_specs = build_scene(spec)
    surfaces = s.surfaces(patch)
    occ = occluders_with_season(s, tree_specs)
    gm = s.ground_mesh()
    bio = spec.get("biology", True)

    rows, prows = [], []
    for su in surfaces:
        r = solve_surface(su, wx, occ, ground_mesh=gm, keep_hourly=True)
        mo = moisture.time_of_wetness(
            r["rain_hourly"], r["poa_hourly"], wx.temp_air,
            wx.rel_humidity, wx.wind_speed, r["svf"], biology=bio)
        row = summarise(r, mo)
        w = np.full(r["n_patches"], r["patch_area"])   # it is one number per surface
        row.update(
            scenario=spec["key"],
            mould_index=float(np.average(mo["mould_index"], weights=w)),
            mould_peak=float(np.average(mo["mould_peak"], weights=w)),
            moss_carbon_yr=float(np.average(mo["moss_carbon_yr"], weights=w)),
            moss_years_est=float(biogrowth.years_to_cover(
                np.average(mo["moss_carbon_yr"], weights=w))),
            moss_productive_h=float(np.average(mo["moss_productive_h"], weights=w)),
            surface_rh_mean=float(np.average(mo["surface_rh_mean"], weights=w)),
            overcool_h=float(np.average(mo["overcool_h"], weights=w)),
        )
        rows.append(row)
        xyz = r["patch_xyz"]
        prows.append(pd.DataFrame({
            "scenario": spec["key"], "surface": r["label"], "kind": r["kind"],
            "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
            "kwh_m2": r["kwh_patch"], "wdr_l_m2": r["wdr_patch"],
            "hours_wet": mo["hours_wet"],
            "longest_wet_spell": mo["longest_wet_spell"],
            "mould_index": mo["mould_index"], "mould_peak": mo["mould_peak"],
            "moss_carbon_yr": mo["moss_carbon_yr"],
            "moss_years_est": np.clip(mo["moss_years_est"], 0, 999),
            "surface_rh_mean": mo["surface_rh_mean"],
            "overcool_h": mo["overcool_h"],
            "svf": r["svf"], "patch_area": w}))
        del r, mo
    return pd.DataFrame(rows), pd.concat(prows, ignore_index=True), s


def _slope(df, facing):
    """The roof plane facing north or south, by azimuth."""
    roof = df[df["kind"] == "roof"]
    if facing == "north":
        m = (roof.azimuth_deg < 90) | (roof.azimuth_deg > 270)
    else:
        m = (roof.azimuth_deg >= 90) & (roof.azimuth_deg <= 270)
    return roof[m]


def _wmean(g, col):
    return float(np.average(g[col], weights=g.area_m2)) if len(g) else float("nan")


def summarise_scenarios(surf):
    """One row per scenario: the numbers a reader would actually compare."""
    out = []
    for key, g in surf.groupby("scenario", sort=True):
        env = g[g["kind"].isin(["wall", "gable", "roof"])]
        n, s = _slope(g, "north"), _slope(g, "south")
        out.append(dict(
            scenario=key,
            sun=_wmean(env, "kwh_m2_mean"),
            rain=_wmean(env, "wdr_mean"),
            wet=_wmean(env, "hours_wet_mean"),
            shading_loss=_wmean(env, "shading_loss_pct"),
            svf=_wmean(env, "svf_mean"),
            mould=_wmean(env, "mould_peak"),
            moss=_wmean(env, "moss_carbon_yr"),
            moss_years=float(biogrowth.years_to_cover(
                _wmean(env, "moss_carbon_yr"))),
            overcool_h=_wmean(env, "overcool_h"),
            roof_sun=_wmean(g[g["kind"] == "roof"], "kwh_m2_mean"),
            roof_wet=_wmean(g[g["kind"] == "roof"], "hours_wet_mean"),
            north_sun=_wmean(n, "kwh_m2_mean"), south_sun=_wmean(s, "kwh_m2_mean"),
            north_wet=_wmean(n, "hours_wet_mean"), south_wet=_wmean(s, "hours_wet_mean"),
            north_moss=_wmean(n, "moss_carbon_yr"), south_moss=_wmean(s, "moss_carbon_yr"),
            north_moss_yr=float(biogrowth.years_to_cover(_wmean(n, "moss_carbon_yr"))),
            south_moss_yr=float(biogrowth.years_to_cover(_wmean(s, "moss_carbon_yr"))),
            north_mould=_wmean(n, "mould_peak"), south_mould=_wmean(s, "mould_peak"),
        ))
    return pd.DataFrame(out).set_index("scenario")


def scene_json(spec, s, surf, patches):
    """Geometry and results for the 3D page, in one small file per scenario."""
    g = surf[surf.scenario == spec["key"]]
    b = spec["building"]
    return dict(
        key=spec["key"], name=spec["name"], question=spec["question"],
        building=dict(centre=b["centre"], length=b["length"], width=b["width"],
                      eave=b["eave_height"], ridge=b["ridge_height"],
                      ridge_azimuth=b["ridge_azimuth"], eave_depth=b["eave_depth"]),
        trees=[dict(id=t["id"], x=t["position"][0], y=t["position"][1],
                    h=t["height"], r=t["canopy_radius"], profile=t["profile"])
               for t in spec.get("trees", [])],
        neighbours=[dict(id=n["id"], footprint=n["footprint"], h=n["height"])
                    for n in spec.get("neighbours", [])],
        awnings=[dict(id=a["id"], anchor=a["anchor"], azimuth=a["azimuth"],
                      width=a["width"], depth=a["depth"])
                 for a in spec.get("awnings", [])],
        surfaces=[dict(name=r.surface, kind=r["kind"],
                       az=round(float(r.azimuth_deg), 1),
                       tilt=round(float(r.tilt_deg), 1),
                       area=round(float(r.area_m2), 1),
                       sun=round(float(r.kwh_m2_mean), 1),
                       rain=round(float(r.wdr_mean), 1),
                       wet=int(round(float(r.hours_wet_mean))),
                       spell=int(round(float(r.longest_wet_spell_h))),
                       svf=round(float(r.svf_mean), 3),
                       moss=round(float(r.moss_carbon_yr), 1),
                       moss_years=round(float(r.moss_years_est), 1),
                       mould=round(float(r.mould_peak), 2),
                       overcool=int(round(float(r.overcool_h))))
                  for _, r in g.iterrows()],
    )


def sun_paths(site, year, step="10min"):
    """Real solar geometry for three reference days, for the 3D page.

    The animation would look plausible with a hand-drawn arc. It would also be
    wrong: at 47.5 N the sun reaches 66 degrees in June and 19 in December, and
    that difference is the whole reason a north slope never dries in winter.
    Baking the real track keeps the picture honest.
    """
    import pvlib
    loc = pvlib.location.Location(site["lat"], site["lon"], site["tz"], site["alt"])
    out = {}
    for label, date in [("jun", f"{year}-06-21"), ("mar", f"{year}-03-21"),
                        ("dec", f"{year}-12-21")]:
        t = pd.date_range(f"{date} 00:00", f"{date} 23:50", freq=step, tz=site["tz"])
        sp = loc.get_solarposition(t)
        el = 90.0 - sp["apparent_zenith"].values
        keep = el > -6.0                       # civil twilight and up
        out[label] = dict(
            hour=[round(h, 2) for h in (t.hour + t.minute / 60.0)[keep]],
            az=[round(float(a), 2) for a in sp["azimuth"].values[keep]],
            el=[round(float(e), 2) for e in el[keep]])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", type=float, default=0.35)
    ap.add_argument("--only", default="", help="comma-separated keys, e.g. A,B")
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    specs = scenarios.all_scenarios()
    if a.only:
        want = {k.strip().upper() for k in a.only.split(",")}
        specs = [s for s in specs if s["key"] in want]

    site = scenarios.SITE
    wx = weather3.load(site["lat"], site["lon"], site["tz"], site["alt"],
                       scenarios.YEAR)
    print(f"Five controlled houses - identical building, identical weather")
    print(f"  site {site['lat']:.4f}, {site['lon']:.4f} | {wx.source}")
    print(f"  {wx.rain_mm.sum():.0f} mm rain over {(wx.rain_mm > 0.05).sum()} wet hours"
          f" | mean wind {wx.wind_speed.mean():.1f} m/s"
          f" | mean RH {wx.rel_humidity.mean():.0f}%\n")

    all_surf, all_pat, scenes = [], [], []
    for spec in specs:
        t0 = time.time()
        print(f"{spec['key']}  {spec['name']}")
        print(f"    {spec['question']}")
        surf, pat, s = solve(spec, a.patch, wx)
        all_surf.append(surf); all_pat.append(pat)
        scenes.append(scene_json(spec, s, surf, pat))

        env = surf[surf["kind"].isin(["wall", "gable", "roof"])]
        n, so = _slope(surf, "north"), _slope(surf, "south")
        print(f"    {len(surf)} surfaces, {len(pat):,} patches, {time.time()-t0:.0f}s")
        print(f"    envelope: sun {_wmean(env,'kwh_m2_mean'):.0f} kWh/m2 | "
              f"wet {_wmean(env,'hours_wet_mean'):.0f} h | "
              f"mould peak {_wmean(env,'mould_peak'):.2f} | "
              f"moss {_wmean(env,'moss_carbon_yr'):.0f}")
        print(f"    north slope  sun {_wmean(n,'kwh_m2_mean'):6.0f}  "
              f"wet {_wmean(n,'hours_wet_mean'):5.0f} h  moss {_wmean(n,'moss_carbon_yr'):.0f}")
        print(f"    south slope  sun {_wmean(so,'kwh_m2_mean'):6.0f}  "
              f"wet {_wmean(so,'hours_wet_mean'):5.0f} h  moss {_wmean(so,'moss_carbon_yr'):.0f}\n")

    surf = pd.concat(all_surf, ignore_index=True)
    pat = pd.concat(all_pat, ignore_index=True)
    surf.to_csv(OUT / "scenario_surfaces.csv", index=False)
    pat.to_csv(OUT / "scenario_patches.csv", index=False)
    summ = summarise_scenarios(surf)
    summ.to_csv(OUT / "scenario_summary.csv")
    (OUT / "scenario_scene.json").write_text(
        json.dumps({"site": site, "year": scenarios.YEAR,
                    "sun_paths": sun_paths(site, scenarios.YEAR),
                    "scenarios": scenes},
                   separators=(",", ":")), encoding="utf-8")

    print("=" * 76)
    print("COMPARED WITH THE OPEN LOT")
    if "A" in summ.index:
        base = summ.loc["A"]
        print(f"{'':44s}{'sun':>8s}{'wet':>8s}{'moss':>8s}")
        for k, r in summ.iterrows():
            nm = next(s["name"] for s in scenarios.all_scenarios() if s["key"] == k)
            if k == "A":
                print(f"  {nm:42s}{r.sun:8.0f}{r.wet:8.0f}{r.moss:8.0f}   (baseline)")
            else:
                print(f"  {nm:42s}{r.sun - base.sun:+8.0f}{r.wet - base.wet:+8.0f}"
                      f"{r.moss - base.moss:+8.0f}")
    print()
    for f in ("scenario_surfaces.csv", "scenario_patches.csv",
              "scenario_summary.csv", "scenario_scene.json"):
        print(f"  -> {OUT / f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
