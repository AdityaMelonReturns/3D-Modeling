"""v3 solver: sun and rain on one scene, with seasonal canopies, hourly output.

Three changes from v2's solver
------------------------------
1. **Occlusion is resolved monthly.** Canopy transmittance now varies through
   the year, so a single visibility weight no longer describes the whole
   calendar. Rather than recompute rays per hour, the ray *hits* are computed
   once and combined with twelve monthly transmittance values -- phenology
   moves over weeks, so monthly is as fine as the input justifies and it keeps
   the cost identical to v2.

2. **Rain uses the same scene as sun.** In v2 the rain model still imported the
   v1 single-box geometry, so it could not see awnings, porches, neighbours or
   a polygon footprint. Sun and rain now share one occluder list and one ray
   engine, differing only in the direction rays are cast.

3. **Hourly series are kept, not just annual sums**, because the moisture
   balance needs them.

Memory note: hourly per-patch arrays are float32 and held one surface at a
time. A 1,300-patch roof is ~45 MB; the balance is run and discarded before
moving on.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_V2 = Path(__file__).resolve().parents[1] / "v1_v2"
if str(_V2) not in sys.path:
    sys.path.insert(0, str(_V2))

import biogrowth                                  # noqa: E402
from raytrace import occlude                      # noqa: E402
from skymodel import sky_radiance, tregenza_patches  # noqa: E402

TERMINAL_VELOCITY_MS = 5.0
MIN_RAIN_MM = 0.05


# ------------------------------------------------------------------ helpers
def _hits(origins, directions, geom) -> np.ndarray:
    return occlude(origins, directions, geom)


def _weights_monthly(hit_by_occ, trans_monthly):
    """Combine per-occluder hit masks into a (12, n_pts, n_dir) weight array.

    hit_by_occ   : list of (n_pts, n_dir) bool arrays, one per occluder
    trans_monthly: list of (12,) transmittance arrays, aligned with the above
    """
    n_p, n_d = hit_by_occ[0].shape if hit_by_occ else (0, 0)
    W = np.ones((12, n_p, n_d), dtype=np.float32)
    for hit, tm in zip(hit_by_occ, trans_monthly):
        for m in range(12):
            W[m] *= np.where(hit, np.float32(tm[m]), np.float32(1.0))
    return W


def _bin_sun(wx, bin_deg=2.0):
    up = wx.elevation > 0.5
    key = np.c_[np.round(wx.solar_azimuth[up] / bin_deg).astype(int),
                np.round(wx.elevation[up] / bin_deg).astype(int)]
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    az, el = np.radians(uniq[:, 0] * bin_deg), np.radians(uniq[:, 1] * bin_deg)
    dirs = np.c_[np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)]
    return up, inv, dirs


def _rain_vectors(wind_dir, wind_ms):
    """Unit vectors pointing back along incoming rain, toward its source."""
    el = np.arctan2(TERMINAL_VELOCITY_MS, np.maximum(wind_ms, 0.3))
    az = np.radians(wind_dir)
    return np.c_[np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)]


# -------------------------------------------------------------------- solve
def solve_surface(surface, wx, occluders, *, albedo=0.2, ground_mesh=None,
                  sun_bin_deg=2.0, rain_bin_deg=5.0, ground_samples=300,
                  seed=0, keep_hourly=True):
    """Annual sun and rain for one surface, with hourly series if asked.

    occluders: list of (geometry, transmittance) where transmittance is either
    a float (opaque or constant) or a (12,) array of monthly values.
    """
    pts = surface.patches
    n = surface.normal
    n_p = len(pts)
    az_s, tilt_s = surface.azimuth_tilt
    month0 = wx.month - 1                                  # 0..11 per hour

    # normalise occluder transmittances to monthly arrays
    occ = []
    for geom, tr in occluders:
        tm = np.asarray(tr, dtype=float)
        tm = np.full(12, float(tm)) if tm.ndim == 0 else tm
        occ.append((geom, tm))

    # ------------------------------------------------------------ sky diffuse
    sky_dirs, sky_om = tregenza_patches()
    L = sky_radiance(wx, wx.sun_vectors(), sky_dirs, sky_om)       # (h, 145)
    geom_f = np.maximum(sky_dirs @ n, 0.0) * sky_om                # (145,)
    live = geom_f > 1e-9

    hits, trans = [], []
    if live.any():
        sd = sky_dirs[live]
        o = np.repeat(pts, len(sd), axis=0)
        d = np.tile(sd, (n_p, 1))
        for geom, tm in occ:
            hits.append(_hits(o, d, geom).reshape(n_p, len(sd)))
            trans.append(tm)
    Wsky = _weights_monthly(hits, trans) if hits else np.ones((12, n_p, int(live.sum())), np.float32)

    Lg = (L * geom_f[None, :])[:, live]                            # (h, n_live)
    sky_h = np.zeros((n_p, len(L)), dtype=np.float32)
    for m in range(12):
        sel = month0 == m
        if sel.any():
            sky_h[:, sel] = (Wsky[m] @ Lg[sel].T).astype(np.float32)
    sky_open_h = Lg.sum(axis=1)

    # ------------------------------------------------------------------ beam
    up, cell_of_hour, cell_dirs = _bin_sun(wx, sun_bin_deg)
    cos_aoi = cell_dirs @ n
    front = cos_aoi > 1e-6
    hits, trans = [], []
    if front.any():
        fd = cell_dirs[front]
        o = np.repeat(pts, len(fd), axis=0)
        d = np.tile(fd, (n_p, 1))
        for geom, tm in occ:
            hits.append(_hits(o, d, geom).reshape(n_p, len(fd)))
            trans.append(tm)
    Wb = _weights_monthly(hits, trans) if hits else np.ones((12, n_p, int(front.sum())), np.float32)

    lit = np.zeros((12, n_p, len(cell_dirs)), dtype=np.float32)
    lit[:, :, front] = Wb
    dni_up = wx.dni[up]
    beam_open_up = dni_up * np.maximum(cos_aoi[cell_of_hour], 0.0)

    beam_h = np.zeros((n_p, len(L)), dtype=np.float32)
    idx_up = np.flatnonzero(up)
    mon_up = month0[up]
    for m in range(12):
        sel = mon_up == m
        if sel.any():
            beam_h[:, idx_up[sel]] = (lit[m][:, cell_of_hour[sel]]
                                      * beam_open_up[sel][None, :]).astype(np.float32)

    # ------------------------------------------------------- ground reflected
    rng = np.random.default_rng(seed)
    u1, u2 = rng.random(ground_samples), rng.random(ground_samples)
    r_, th = np.sqrt(u1), 2 * np.pi * u2
    local = np.c_[r_ * np.cos(th), r_ * np.sin(th), np.sqrt(np.clip(1 - u1, 0, 1))]
    helper = np.array([0., 0., 1.]) if abs(n[2]) < 0.9 else np.array([1., 0., 0.])
    t1 = np.cross(helper, n); t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    hemi = local[:, 0:1] * t1 + local[:, 1:2] * t2 + local[:, 2:3] * n
    down = hemi[:, 2] < 0
    gvf = np.zeros(n_p)
    if down.any() and ground_mesh is not None:
        dd = hemi[down]
        o = np.repeat(pts, len(dd), axis=0)
        d = np.tile(dd, (n_p, 1))
        sees = _hits(o, d, ground_mesh).reshape(n_p, len(dd))
        blocked = np.zeros_like(sees)
        for geom, tm in occ:
            if geom is ground_mesh:
                continue
            if tm.max() < 0.5:                        # treat near-opaque as blocking
                blocked |= _hits(o, d, geom).reshape(n_p, len(dd))
        gvf = (sees & ~blocked).sum(axis=1) / len(hemi)
    gnd_h = (wx.ghi[None, :] * albedo * gvf[:, None]).astype(np.float32)
    gvf_open = 0.5 * (1 - np.cos(np.radians(tilt_s)))

    poa_h = beam_h + sky_h + gnd_h

    # ------------------------------------------------------------------ rain
    wet = wx.rain_mm > MIN_RAIN_MM
    rain_h = np.zeros((n_p, len(L)), dtype=np.float32)
    wdr_open_h = np.zeros(len(L))
    if wet.any():
        # Rain flux onto a surface of ANY tilt, not just a vertical wall.
        # ISO 15927-3 gives the wind-driven term for a wall; on its own it is
        # wrong for a roof -- it ignores the free-fall component entirely and
        # applies an azimuthal cosine to a surface that barely has an azimuth.
        # Split the flux properly:
        #     free fall    R * cos(tilt)
        #     wind-driven  (2/9) * v * R^(8/9) * sin(tilt) * cos(D - theta)
        # At tilt 90 this reduces exactly to the ISO wall formula.
        R = wx.rain_mm[wet]
        v = wx.wind_speed[wet]
        cos_t = np.cos(np.radians(tilt_s))
        sin_t = np.sin(np.radians(tilt_s))
        cos_az = np.cos(np.radians(wx.wind_dir[wet] - az_s))
        free_fall = R * max(cos_t, 0.0)
        wind_driven = np.where(cos_az > 0,
                               (2.0 / 9.0) * v * np.power(R, 8.0 / 9.0)
                               * sin_t * cos_az, 0.0)
        driving = free_fall + wind_driven
        wdr_open_h[wet] = driving

        vec = _rain_vectors(wx.wind_dir[wet], wx.wind_speed[wet])
        el_deg = np.degrees(np.arcsin(np.clip(vec[:, 2], -1, 1)))
        key = np.c_[np.round(wx.wind_dir[wet] / rain_bin_deg).astype(int),
                    np.round(el_deg / rain_bin_deg).astype(int)]
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        caz, cel = np.radians(uniq[:, 0] * rain_bin_deg), np.radians(uniq[:, 1] * rain_bin_deg)
        rdirs = np.c_[np.cos(cel) * np.sin(caz), np.cos(cel) * np.cos(caz), np.sin(cel)]
        fr = rdirs @ n > 1e-6
        hits, trans = [], []
        if fr.any():
            fd = rdirs[fr]
            o = np.repeat(pts, len(fd), axis=0)
            d = np.tile(fd, (n_p, 1))
            for geom, tm in occ:
                hits.append(_hits(o, d, geom).reshape(n_p, len(fd)))
                trans.append(tm)
        Wr = _weights_monthly(hits, trans) if hits else np.ones((12, n_p, int(fr.sum())), np.float32)
        expo = np.zeros((12, n_p, len(rdirs)), dtype=np.float32)
        expo[:, :, fr] = Wr
        idx_wet = np.flatnonzero(wet)
        mon_wet = month0[wet]
        for m in range(12):
            sel = mon_wet == m
            if sel.any():
                rain_h[:, idx_wet[sel]] = (expo[m][:, inv[sel]]
                                           * driving[sel][None, :]).astype(np.float32)

    svf = (Wsky.mean(axis=0) @ sky_om[live]) / (2 * np.pi) if live.any() else np.zeros(n_p)

    out = dict(
        label=surface.label, kind=surface.kind,
        azimuth=float(az_s), tilt=float(tilt_s),
        area_m2=float(surface.area), n_patches=n_p,
        patch_area=surface.patch_area, patch_xyz=pts, svf=svf,
        kwh_patch=poa_h.sum(axis=1) / 1000.0,
        beam_patch=beam_h.sum(axis=1) / 1000.0,
        sky_patch=sky_h.sum(axis=1) / 1000.0,
        gnd_patch=gnd_h.sum(axis=1) / 1000.0,
        wdr_patch=rain_h.sum(axis=1),
        kwh_open=float((beam_open_up.sum() + sky_open_h.sum()
                        + (wx.ghi * albedo * gvf_open).sum()) / 1000.0),
        wdr_open=float(wdr_open_h.sum()),
        sun_hours_patch=((beam_h > 120).sum(axis=1)).astype(float),
    )
    if keep_hourly:
        out["poa_hourly"] = poa_h
        out["rain_hourly"] = rain_h
    return out


def summarise(r, moist=None) -> dict:
    w = np.full(r["n_patches"], r["patch_area"])
    k = r["kwh_patch"]
    row = dict(
        surface=r["label"], kind=r["kind"],
        azimuth_deg=round(r["azimuth"], 1), tilt_deg=round(r["tilt"], 1),
        area_m2=round(r["area_m2"], 1), n_patches=r["n_patches"],
        kwh_m2_unshaded=round(r["kwh_open"], 1),
        kwh_m2_mean=round(float(np.average(k, weights=w)), 1),
        kwh_m2_min=round(float(k.min()), 1), kwh_m2_max=round(float(k.max()), 1),
        shading_loss_pct=round(100 * (1 - float(np.average(k, weights=w)) / r["kwh_open"]), 1)
        if r["kwh_open"] else 0.0,
        beam_mean=round(float(np.average(r["beam_patch"], weights=w)), 1),
        sky_mean=round(float(np.average(r["sky_patch"], weights=w)), 1),
        gnd_mean=round(float(np.average(r["gnd_patch"], weights=w)), 1),
        svf_mean=round(float(np.average(r["svf"], weights=w)), 3),
        wdr_unsheltered=round(r["wdr_open"], 1),
        wdr_mean=round(float(np.average(r["wdr_patch"], weights=w)), 1),
    )
    if moist is not None:
        row.update(
            hours_wet_mean=round(float(np.average(moist["hours_wet"], weights=w))),
            hours_wet_max=int(moist["hours_wet"].max()),
            longest_wet_spell_h=int(moist["longest_wet_spell"].max()),
            wet_events=round(float(np.average(moist["n_wet_events"], weights=w))),
        )
        # biology fields only exist when time_of_wetness ran with biology=True
        if "mould_peak" in moist:
            # years-to-cover is derived from the area-weighted carbon rate, not
            # averaged over the patches' own year counts: see years_to_cover.
            moss_c = float(np.average(moist["moss_carbon_yr"], weights=w))
            row.update(
                mould_peak=round(float(np.average(moist["mould_peak"], weights=w)), 2),
                mould_max=round(float(moist["mould_peak"].max()), 2),
                moss_carbon_yr=round(moss_c),
                moss_years_est=round(biogrowth.years_to_cover(moss_c), 1),
                surface_rh_mean=round(float(np.average(moist["surface_rh_mean"], weights=w)), 1),
                overcool_h=round(float(np.average(moist["overcool_h"], weights=w))),
            )
    return row
