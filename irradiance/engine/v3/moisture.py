"""Surface moisture balance: how long each patch actually stays wet.

Why this replaces the v2 "damp index"
-------------------------------------
v2 ranked surfaces with

    damp_risk = normalise(rain) * (1 - normalise(sun))

which has no units, cannot be compared between buildings, and cannot carry a
threshold. It was a plausible-looking ordering, not a measurement.

v3 runs an hourly water balance on every patch instead:

    W(t+1) = clip( W(t) + rain_on_patch(t) - evaporation(t), 0, W_max )

and reports **hours per year with W > 0** -- time of wetness. That is a real
quantity, it is what building-science damage models (mould growth indices,
freeze-thaw counts, corrosion classes) actually consume, and two buildings on
different sites can be compared with it directly.

Evaporation
-----------
Penman open-water evaporation, which is the right form for a wetted surface
where water is freely available:

    E = D/(D+g) * Rn/lambda  +  g/(D+g) * 6.43*(1 + 0.536*u)*VPD / lambda

    D      slope of the saturation vapour pressure curve   [kPa/K]
    g      psychrometric constant ~0.0665                  [kPa/K]
    Rn     net radiation absorbed by the surface           [MJ/m2/h]
    lambda latent heat of vaporisation 2.45                [MJ/kg]
    u      wind speed at the surface                       [m/s]
    VPD    vapour pressure deficit                         [kPa]

Stated assumptions, because they matter:
  * Net radiation is taken as absorbed shortwave minus a fixed longwave loss.
    Absorptivity 0.7 suits weathered timber or painted siding; a bright roof
    would be lower.
  * Wind at the surface is reduced from the 10 m value by a shelter factor
    derived from the patch's own sky view -- a patch tucked under an eave sees
    less wind as well as less sky. This is a first-order treatment, not CFD.
  * W_max is the film a surface can hold before the rest runs off. 0.3 mm is a
    reasonable value for a rough vertical surface; a horizontal one holds more.
  * There is no absorption into the material and no overnight condensation.
    Both would lengthen time of wetness, so these numbers are a lower bound.
"""
from __future__ import annotations

import numpy as np

LAMBDA_MJ_KG = 2.45         # latent heat of vaporisation
GAMMA_KPA_K = 0.0665        # psychrometric constant at sea level
ABSORPTIVITY = 0.70         # shortwave absorbed by a weathered surface
LW_LOSS_W_M2 = 45.0         # net longwave loss, clear-ish sky, representative
W_MAX_MM = 0.30             # film held before run-off, vertical surface
WET_THRESHOLD_MM = 0.02     # below this the surface counts as dry


def saturation_vapour_pressure(t_c):
    """Tetens. kPa."""
    return 0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))


def svp_slope(t_c):
    """d(es)/dT, kPa/K."""
    es = saturation_vapour_pressure(t_c)
    return 4098.0 * es / (t_c + 237.3) ** 2


def evaporation_mm_per_hour(poa_w_m2, temp_c, rh_pct, wind_ms):
    """Penman open-water evaporation for a wetted surface, mm/h.

    poa_w_m2 may be (n_hours,) or (n_patches, n_hours) -- the others broadcast.
    """
    es = saturation_vapour_pressure(temp_c)
    ea = es * np.clip(rh_pct, 1, 100) / 100.0
    vpd = np.maximum(es - ea, 0.0)
    D = svp_slope(temp_c)

    # net radiation, MJ/m2 per hour
    rn_w = ABSORPTIVITY * np.asarray(poa_w_m2) - LW_LOSS_W_M2
    rn = np.maximum(rn_w, 0.0) * 3600.0 / 1e6

    rad_term = (D / (D + GAMMA_KPA_K)) * rn / LAMBDA_MJ_KG
    aero_daily = 6.43 * (1.0 + 0.536 * np.maximum(wind_ms, 0.0)) * vpd / LAMBDA_MJ_KG
    aero_term = (GAMMA_KPA_K / (D + GAMMA_KPA_K)) * aero_daily / 24.0
    return np.maximum(rad_term + aero_term, 0.0)


def wind_at_surface(wind_ms, svf):
    """Reduce the 10 m wind to a sheltered surface value.

    A patch that can only see a small part of the sky is also tucked out of the
    wind. Scaling by sqrt(svf/0.5) gives full speed on an exposed vertical wall
    (svf 0.5) and ~40% under a deep eave (svf 0.08). First-order, and stated as
    such -- the rigorous answer needs a wind field.
    """
    return np.asarray(wind_ms) * np.sqrt(np.clip(np.asarray(svf) / 0.5, 0.05, 1.0))


def time_of_wetness(rain_on_patch, poa, temp_c, rh_pct, wind_ms, svf, *,
                    w_max=W_MAX_MM, wet_threshold=WET_THRESHOLD_MM,
                    chunk=256, biology=None):
    """Hourly water balance per patch.

    rain_on_patch : (n_patches, n_hours) wind-driven rain reaching the patch, mm/h
    poa           : (n_patches, n_hours) total irradiance on the patch, W/m2
    temp_c, rh_pct, wind_ms : (n_hours,)
    svf           : (n_patches,) sky view factor, used for wind shelter

    Returns dict with per-patch:
        hours_wet          hours per year with a water film present
        longest_wet_spell  the longest unbroken wet run, hours
        n_wet_events       how many separate wetting events
        evap_mm            total evaporation, mm/yr
        rain_mm            total driving rain received, mm/yr

    biology : None, True, or a dict of options passed to engine/v3/biogrowth.
        When set, the VTT mould index and the moss carbon balance are advanced
        inside this same hourly loop and returned alongside. They are stepped
        here rather than afterwards for one reason: both are path-dependent --
        mould that grows in autumn and declines over winter does not end where
        a model fed annual averages would put it -- and keeping the hourly film
        would cost 2.5 GB on the city run. Stepping in place costs one float
        per patch.

        Options: sensitivity, decline (material classes), absorptivity,
        emissivity (surface energy balance).

        Adds per-patch:
            mould_index        VTT index at the end of the year, 0-6
            mould_peak         highest value reached during the year
            moss_carbon_yr     net moss carbon gain per year (the rate)
            moss_years_est     years to established cover at that rate
            moss_productive_h  hours hydrated AND in net carbon gain
            surface_rh_mean    mean RH at the surface, %
            overcool_h         hours the surface sat below air temperature
    """
    rain_on_patch = np.asarray(rain_on_patch, dtype=np.float32)
    poa = np.asarray(poa, dtype=np.float32)
    n_p, n_h = rain_on_patch.shape

    hours_wet = np.zeros(n_p, dtype=np.int32)
    longest = np.zeros(n_p, dtype=np.int32)
    events = np.zeros(n_p, dtype=np.int32)
    evap_tot = np.zeros(n_p, dtype=np.float64)

    bio = {} if biology is None or biology is False else (
        {} if biology is True else dict(biology))
    want_bio = biology is not None and biology is not False
    if want_bio:
        import biogrowth as BG
        mould_i = np.zeros(n_p); mould_p = np.zeros(n_p)
        moss_c = np.zeros(n_p); moss_y = np.zeros(n_p); moss_h = np.zeros(n_p)
        srh_sum = np.zeros(n_p); overcool = np.zeros(n_p)

    for a in range(0, n_p, chunk):
        b = min(a + chunk, n_p)
        u = wind_at_surface(wind_ms[None, :], svf[a:b, None])
        E = evaporation_mm_per_hour(poa[a:b], temp_c[None, :],
                                    rh_pct[None, :], u).astype(np.float32)

        if want_bio:
            mould = BG.MouldIndex(b - a,
                                  sensitivity=bio.get("sensitivity", "sensitive"),
                                  decline=bio.get("decline", "relevant"))
            moss = BG.MossIndex(b - a)
            t_surf = BG.surface_temperature(
                poa[a:b], temp_c[None, :], rh_pct[None, :], u, svf[a:b, None],
                absorptivity=bio.get("absorptivity", BG.ABSORPTIVITY),
                emissivity=bio.get("emissivity", BG.EMISSIVITY))

        W = np.zeros(b - a, dtype=np.float32)
        run = np.zeros(b - a, dtype=np.int32)
        prev_wet = np.zeros(b - a, dtype=bool)
        # The biology models need to know which hours carried a water film,
        # and that is only known once the water balance has run. Recording it
        # costs one bool per patch-hour (2 MB a chunk) and buys the whole
        # biology step a vectorised path -- see the note below.
        wet_series = np.zeros((b - a, n_h), dtype=bool) if want_bio else None
        for h in range(n_h):
            W = W + rain_on_patch[a:b, h]
            dry = np.minimum(W, E[:, h])
            W = np.clip(W - dry, 0.0, w_max)
            evap_tot[a:b] += dry
            wet = W > wet_threshold
            hours_wet[a:b] += wet
            events[a:b] += (wet & ~prev_wet)
            run = np.where(wet, run + 1, 0)
            longest[a:b] = np.maximum(longest[a:b], run)
            prev_wet = wet
            if want_bio:
                wet_series[:, h] = wet

        if want_bio:
            # Everything biological happens here, over the whole chunk at
            # once, rather than inside the hourly loop above.
            #
            # Stepping it hour by hour was correct but ten times slower: on a
            # city surface a chunk is about 11 patches, so each hourly call
            # spent nearly all its time in numpy call overhead instead of
            # arithmetic -- 1.7 billion calls for one city run, which is
            # three hours of doing almost nothing. The results are identical
            # either way and tests/test_biogrowth.py asserts that.
            srh = BG.surface_rh(t_surf, temp_c[None, :], rh_pct[None, :],
                                film_present=wet_series)
            mould.run_series(t_surf, srh)
            moss.run_series(wet_series, poa[a:b], t_surf)
            srh_sum[a:b] = srh.sum(axis=1)
            overcool[a:b] = (t_surf < temp_c[None, :]).sum(axis=1)
            del srh, wet_series

        if want_bio:
            mould_i[a:b] = mould.M
            mould_p[a:b] = mould.peak
            moss_c[a:b] = moss.carbon_per_year
            moss_y[a:b] = moss.years_to()
            moss_h[a:b] = moss.wet_productive

    out = dict(
        hours_wet=hours_wet.astype(float),
        longest_wet_spell=longest.astype(float),
        n_wet_events=events.astype(float),
        evap_mm=evap_tot,
        rain_mm=rain_on_patch.sum(axis=1).astype(float),
    )
    if want_bio:
        out.update(mould_index=mould_i, mould_peak=mould_p,
                   moss_carbon_yr=moss_c, moss_years_est=moss_y,
                   moss_productive_h=moss_h,
                   surface_rh_mean=srh_sum / max(n_h, 1),
                   overcool_h=overcool)
    return out


def wetness_class(hours):
    """A plain-language band for a time-of-wetness figure.

    Boundaries follow the spirit of ISO 9223's time-of-wetness categories
    (originally for atmospheric corrosion), which bracket annual wet hours at
    10, 250, 2500 and 5500. Useful for colouring a map and for saying something
    a non-specialist can act on.
    """
    h = np.asarray(hours)
    out = np.full(h.shape, "dry", dtype=object)
    out[h > 250] = "occasionally damp"
    out[h > 1000] = "frequently damp"
    out[h > 2500] = "persistently wet"
    out[h > 4500] = "almost always wet"
    # a scalar in gives a plain string back, not a 0-d object array that the
    # caller has to index to use
    return str(out.item()) if out.ndim == 0 else out
