"""Biological growth on a building surface, stepped hour by hour.

Three things live here, and they are not equally well founded. The difference
is the most important thing on this page, so it is stated first:

  MouldIndex   The VTT model of Hukka & Viitanen (1999) as updated by Ojanen,
               Viitanen et al. (2010). Published, peer-reviewed, with fitted
               coefficients and four material sensitivity classes. Every
               number below is transcribed from the source, not chosen by us.

  surface_temperature / surface_rh
               A standard steady-state surface energy balance. The physics is
               textbook; the point of including it is Kuenzel's (2007) finding
               that night-time radiative overcooling, not rain, is what drives
               algae and fungi on lightweight facades -- the surface drops
               below the dew point of the air around it and wets itself.

  MossIndex    OURS. There is no published moss-on-roof growth equation; we
               looked. What exists is bryophyte ecophysiology, and this is
               built from it rather than invented: mosses are poikilohydric,
               so they fix carbon only while hydrated and sit inert when dry.
               The index is a carbon balance over the hours the surface
               actually carries a film. It is NOT calibrated against surveyed
               roofs and must not be read as a prediction of coverage.

Why the moss model is worth having anyway
-----------------------------------------
The previous index in risk.py multiplied wetness by shade. The physiology says
that double-counts: a moss on a roof is not short of light. Light saturation
in bryophytes sits around 30-270 umol/m2/s (Glime, Bryophyte Ecology), which a
north-facing slope already passes for much of a wet winter day. Shade does not
help moss by being shade. It helps by stopping the surface drying, and the
water balance in moisture.py already computes that directly.

So this model says something the old one could not: moss on a roof is
hydration-limited, not light-limited. The sun term is there to take growth
away through photoinhibition when the surface is dry and bright, not to add it.

References
----------
Hukka, A. & Viitanen, H. (1999). A mathematical model of mould growth on
    wooden material. Wood Science and Technology 33(6), 475-485.
Ojanen, T., Viitanen, H., Peuhkuri, R., Lahdesmaki, K., Vinha, J. & Salminen,
    K. (2010). Mold growth modeling of building structures using sensitivity
    classes of materials. Thermal Performance of the Exterior Envelopes of
    Whole Buildings XI (Buildings XI), ASHRAE.
Kuenzel, H.M. (2007). Factors determining surface moisture on external walls.
    Thermal Performance of the Exterior Envelopes of Whole Buildings X.
Sedlbauer, K. (2001). Prediction of mould fungus formation on the surface of
    and inside building components. Dissertation, Fraunhofer IBP.
Glime, J.M. Bryophyte Ecology, vol. 1, ch. 9 (light) and ch. 7-8 (water
    relations). Michigan Technological University.
Proctor, M.C.F. et al. (2007). Desiccation tolerance in bryophytes: a review.
    The Bryologist 110(4), 595-621.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# VTT mould model
# ---------------------------------------------------------------------------
#
# dM/dt = k1(M) * k2(M) / (168 * exp(-0.68 lnT - 13.9 ln RH + 0.14 W - 0.33 SQ + 66.02))
#
# The denominator is the time to mould initiation in WEEKS, so the 168 converts
# it to hours. This matters: at least one secondary source prints the same
# coefficients with the reciprocal lost, which makes the model run roughly
# 40,000 times too fast. tests/test_biogrowth.py pins the published initiation
# time at 20 C / 97% RH so that mistake cannot come back.
#
# W  timber species, 0 = pine, 1 = spruce
# SQ surface quality, 0 = sawn, 1 = kiln dried
VTT_B = (-0.68, -13.9, 0.14, -0.33, 66.02)
VTT_WEEK_H = 168.0

# Ojanen et al. (2010) Table: the four sensitivity classes. k11 is the growth
# rate below M = 1, k12 at and above it; A, B, C give the ceiling Mmax; RHmin
# is the critical humidity floor for that class.
SENSITIVITY = {
    "very sensitive":  dict(k11=1.0,   k12=2.0,   A=1.0, B=7.0, C=2.0, rh_min=80.0),
    "sensitive":       dict(k11=0.578, k12=0.386, A=0.3, B=6.0, C=1.0, rh_min=80.0),
    "medium resistant": dict(k11=0.072, k12=0.097, A=0.0, B=5.0, C=1.5, rh_min=85.0),
    "resistant":       dict(k11=0.033, k12=0.014, A=0.0, B=3.0, C=1.0, rh_min=85.0),
}

# Ojanen et al. (2010), relative decline coefficient Cmat. 1.0 is the original
# wood behaviour; the slower classes were fitted on wall assemblies and the
# paper itself calls them a first approximation.
DECLINE = {"significant": 1.0, "relevant": 0.5, "slight": 0.25, "negligible": 0.1}

# Decline rates, mould index per hour, measured from the moment conditions
# stopped being favourable. The flat middle band is real: the index holds for
# the first day before resuming its fall.
DECL_FAST, DECL_SLOW = -0.00133, -0.000667
DECL_HOLD_START_H, DECL_HOLD_END_H = 6.0, 24.0

MOULD_BANDS = [(1.0, "none"), (2.0, "initiated"), (3.0, "patchy"),
               (5.0, "visible"), (6.01, "heavy")]


def critical_rh(temp_c):
    """Lowest RH that permits growth, per Ojanen et al. (2010) eq. 1.

    A cubic in temperature below 20 C, flat above it. At exactly 20 C the
    cubic returns 80.04%, which is why the published floor for wood is 80%.
    """
    t = np.asarray(temp_c, float)
    cubic = -0.00267 * t ** 3 + 0.160 * t ** 2 - 3.13 * t + 100.0
    return np.where(t <= 20.0, cubic, 80.0)


def mould_max(rh_pct, temp_c, A, B, C, rh_min):
    """Ceiling on the index for the conditions currently holding.

    Mmax = A + B*x - C*x^2,  x = (RHcrit - RH)/(RHcrit - 100)

    x is 0 at the critical humidity and 1 at saturation, so Mmax rises from A
    to A + B - C as the surface gets wetter.
    """
    rh = np.asarray(rh_pct, float)
    rh_c = np.maximum(critical_rh(temp_c), rh_min)
    x = (rh_c - rh) / (rh_c - 100.0)
    x = np.clip(x, 0.0, 1.0)
    return np.maximum(A + B * x - C * x * x, 0.0)


class MouldIndex:
    """VTT mould index M in [0, 6], advanced one hour at a time.

    Stepping rather than vectorising over the year is deliberate: the city run
    carries 35,972 patches, and an (patches x 8760) hourly array of anything is
    2.5 GB. The state here is one float per patch.
    """

    def __init__(self, n, sensitivity="sensitive", decline="relevant",
                 species=0.0, surface_quality=0.0):
        if sensitivity not in SENSITIVITY:
            raise ValueError(f"unknown sensitivity class {sensitivity!r}; "
                             f"expected one of {sorted(SENSITIVITY)}")
        if decline not in DECLINE:
            raise ValueError(f"unknown decline class {decline!r}; "
                             f"expected one of {sorted(DECLINE)}")
        self.p = SENSITIVITY[sensitivity]
        self.c_mat = DECLINE[decline]
        self.w, self.sq = float(species), float(surface_quality)
        self.M = np.zeros(int(n), float)
        self.peak = np.zeros(int(n), float)
        self._dry_h = np.zeros(int(n), float)      # hours since conditions failed

    def growth_per_hour(self, temp_c, rh_pct):
        """dM/dt under favourable conditions, before the k factors."""
        t = np.clip(np.asarray(temp_c, float), 0.1, 50.0)
        rh = np.clip(np.asarray(rh_pct, float), 1.0, 100.0)
        b1, b2, b3, b4, b5 = VTT_B
        t_m_weeks = np.exp(b1 * np.log(t) + b2 * np.log(rh)
                           + b3 * self.w + b4 * self.sq + b5)
        return 1.0 / (VTT_WEEK_H * t_m_weeks)

    def step(self, temp_c, rh_pct, dt_h=1.0):
        """Advance one hour. temp_c and rh_pct are at the SURFACE."""
        p = self.p
        t = np.asarray(temp_c, float)
        rh = np.asarray(rh_pct, float)

        favourable = (rh >= np.maximum(critical_rh(t), p["rh_min"])) & (t > 0.0) & (t < 50.0)

        k1 = np.where(self.M < 1.0, p["k11"], p["k12"])
        m_max = mould_max(rh, t, p["A"], p["B"], p["C"], p["rh_min"])
        k2 = np.maximum(1.0 - np.exp(2.3 * (self.M - m_max)), 0.0)
        grow = k1 * k2 * self.growth_per_hour(t, rh)

        self._dry_h = np.where(favourable, 0.0, self._dry_h + dt_h)
        decl = np.where(self._dry_h <= DECL_HOLD_START_H, DECL_FAST,
                        np.where(self._dry_h <= DECL_HOLD_END_H, 0.0, DECL_SLOW))
        shrink = self.c_mat * decl

        self.M = np.clip(self.M + np.where(favourable, grow, shrink) * dt_h, 0.0, 6.0)
        self.peak = np.maximum(self.peak, self.M)
        return self.M


    def run_series(self, temp_c, rh_pct, dt_h=1.0):
        """Advance over a whole (n_patches, n_hours) block at once.

        Numerically identical to calling step() hour by hour -- there is a
        test that asserts exactly that -- but an order of magnitude faster on
        the shapes this is actually used with.

        The reason: on a city surface n_patches is about 11, so an hourly
        step() spends almost all of its time in numpy call overhead rather
        than arithmetic. Every driver that does NOT depend on the
        accumulating index is hoisted out of the loop and computed once over
        the whole block, leaving only the genuinely recursive part -- k1 and
        k2, which read M, and the decline clock -- inside it. That takes the
        loop from about 30 numpy calls an hour to 8.
        """
        p = self.p
        t = np.asarray(temp_c, float)
        rh = np.asarray(rh_pct, float)
        if t.ndim != 2:
            raise ValueError("run_series expects (n_patches, n_hours) arrays")

        # hoisted: none of these read M
        favourable = ((rh >= np.maximum(critical_rh(t), p["rh_min"]))
                      & (t > 0.0) & (t < 50.0))
        m_max = mould_max(rh, t, p["A"], p["B"], p["C"], p["rh_min"])
        grow = self.growth_per_hour(t, rh)
        del t, rh

        for h in range(favourable.shape[1]):
            fav = favourable[:, h]
            k1 = np.where(self.M < 1.0, p["k11"], p["k12"])
            k2 = np.maximum(1.0 - np.exp(2.3 * (self.M - m_max[:, h])), 0.0)
            self._dry_h = np.where(fav, 0.0, self._dry_h + dt_h)
            decl = np.where(self._dry_h <= DECL_HOLD_START_H, DECL_FAST,
                            np.where(self._dry_h <= DECL_HOLD_END_H, 0.0, DECL_SLOW))
            self.M = np.clip(
                self.M + np.where(fav, k1 * k2 * grow[:, h],
                                  self.c_mat * decl) * dt_h, 0.0, 6.0)
            self.peak = np.maximum(self.peak, self.M)
        return self.M


def mould_band(index):
    m = np.asarray(index, float)
    out = np.full(m.shape, MOULD_BANDS[-1][1], dtype=object)
    for thr, name in reversed(MOULD_BANDS):
        out[m < thr] = name
    return str(out.item()) if out.ndim == 0 else out


# ---------------------------------------------------------------------------
# Surface temperature and surface humidity
# ---------------------------------------------------------------------------
STEFAN = 5.670374419e-8
ABSORPTIVITY = 0.70          # mid-tone roofing, solar
EMISSIVITY = 0.90            # most non-metallic building surfaces
H_FREE = 5.7                 # W/m2K, still-air convection
H_WIND = 3.8                 # W/m2K per m/s


def sky_temperature(temp_c, rh_pct):
    """Effective sky temperature, K, from air temperature and humidity.

    Clear-sky emissivity after Brutsaert: eps = 1.24 (e/T)^(1/7), with e the
    vapour pressure in hPa and T in K. Humid air radiates more, so the sky runs
    warmer and the surface overcools less -- which is exactly why dry clear
    nights, not wet ones, are when a roof drops below the dew point.
    """
    t_k = np.asarray(temp_c, float) + 273.15
    e_hpa = np.maximum(vapour_pressure(temp_c, rh_pct) * 10.0, 1e-3)   # kPa -> hPa
    eps = np.clip(1.24 * (e_hpa / t_k) ** (1.0 / 7.0), 0.5, 1.0)
    return t_k * eps ** 0.25


def surface_temperature(poa_w_m2, temp_c, rh_pct, wind_ms, svf,
                        absorptivity=ABSORPTIVITY, emissivity=EMISSIVITY):
    """Steady-state surface temperature, degrees C.

    Balances absorbed sun against convection and net long-wave to the sky:

        a*POA = h_c (Ts - Ta) + eps*sigma*SVF*(Ts^4 - Tsky^4)

    Linearised about air temperature, which is accurate to a few tenths of a
    degree over the range that matters here and avoids an inner solve.

    SVF is doing real work: a patch under a dense canopy or deep in a valley
    exchanges long-wave with the tree and the neighbouring roof, both near air
    temperature, instead of with a cold sky. It overcools far less. That is
    the mechanism behind Kuenzel's spotted facades, and it is the reason this
    function takes a sky view factor at all.
    """
    poa = np.asarray(poa_w_m2, float)
    ta = np.asarray(temp_c, float)
    ta_k = ta + 273.15
    t_sky = sky_temperature(ta, rh_pct)
    v = np.asarray(svf, float)

    h_c = H_FREE + H_WIND * np.asarray(wind_ms, float)
    h_r = 4.0 * emissivity * STEFAN * ta_k ** 3                  # linearised
    lw = emissivity * STEFAN * v * (ta_k ** 4 - t_sky ** 4)      # loss, W/m2
    return ta + (absorptivity * poa - lw) / (h_c + h_r * v)


def vapour_pressure(temp_c, rh_pct):
    """Actual vapour pressure, kPa, from air temperature and RH (Tetens)."""
    t = np.asarray(temp_c, float)
    svp = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    return svp * np.clip(np.asarray(rh_pct, float), 0.0, 100.0) / 100.0


def surface_rh(temp_surf_c, temp_air_c, rh_air_pct, film_present=None):
    """RH at the surface, %, from the air's vapour content and the surface's
    own temperature.

    The vapour pressure next to the surface is the air's; what changes is the
    saturation pressure, because the surface is colder or warmer than the air.
    A surface 4 C below ambient on a clear night can sit at 100% while the air
    reads 78%.

    With a water film present the surface is saturated by definition, so
    film_present pins it to 100.
    """
    ts = np.asarray(temp_surf_c, float)
    e = vapour_pressure(temp_air_c, rh_air_pct)
    svp_s = 0.6108 * np.exp(17.27 * ts / (ts + 237.3))
    rh = np.clip(100.0 * e / np.maximum(svp_s, 1e-9), 0.0, 100.0)
    if film_present is not None:
        rh = np.where(np.asarray(film_present, bool), 100.0, rh)
    return rh


# ---------------------------------------------------------------------------
# Moss
# ---------------------------------------------------------------------------
#
# Poikilohydry is the whole model. A moss has no cuticle and no stomata; its
# water content tracks the surface it sits on. Hydrated, it photosynthesises.
# Dry, it is not stressed, it is switched off -- metabolically inert and able
# to stay that way for months. So the clock that matters is not hours of
# sunshine or millimetres of rain. It is hours hydrated.
#
# PAR_PER_W   broadband W/m2 -> PAR umol/m2/s. PAR is about 45% of broadband
#             shortwave, and 1 W/m2 of PAR is about 4.57 umol/m2/s.
# PAR_HALF    half-saturation of the light response. Bryophyte light saturation
#             is reported between 30 and 270 umol/m2/s (Glime, ch. 9); a
#             rectangular hyperbola with K = 50 saturates in that band.
# RESP_20     dark respiration at 20 C, as a fraction of Pmax. Mosses respire
#             while hydrated in the dark, which is why a surface that is wet
#             but permanently sunless still does not accumulate moss.
# T_OPT       photosynthetic optimum. Reported optima span 0-30 C with large
#             scatter; 15 C is mid-range for temperate roof species.
# PHOTOINHIB  loss per hour per unit of saturated light while DESICCATED. A dry
#             moss cannot dissipate absorbed light photochemically, so bright
#             dry hours damage it.
#
# Sun therefore enters this model with BOTH signs, and the distinction is the
# whole point: while the surface is hydrated, light drives photosynthesis and
# helps (saturating fast -- PAR_HALF is low); while it is desiccated, light
# only damages. What makes a sunny roof clean is not that sun is bad for moss.
# It is that sun removes the water, and the hours it removes are worth far more
# than the photosynthesis it would have powered. That coupling lives in the
# water balance in moisture.py, not here, so do not read this module alone and
# conclude that irradiance is protective -- hold wetness fixed and it is not.
PAR_PER_W = 0.45 * 4.57
PAR_HALF = 50.0
RESP_20 = 0.12
T_OPT, T_MIN, T_MAX = 15.0, 0.0, 30.0
PHOTOINHIB = 0.010
Q10 = 2.0

# The one free constant, and the only uncalibrated number in this file: how
# much accumulated net carbon counts as full cover.
#
# We have no measured moss age for any roof, so this cannot be fitted, and
# pretending otherwise would be the dishonest move. It is set so that a
# surface in continuous net gain reaches established cover in about three
# years, which is the order the roofing trade quotes for moss appearing on a
# shaded roof in this climate.
#
# Everything this model actually claims is therefore in the RATIOS -- which
# surface colonises faster, and by how much -- because those depend only on
# the physiology above and not on this constant at all. Scale it and every
# ratio in the results is unchanged. Read the absolute years as illustrative.
MOSS_FULL = 1000.0
ESTABLISHED = 0.85

MOSS_BANDS = [(0.15, "clean"), (0.35, "traces"), (0.60, "patchy"),
              (0.85, "established"), (1.01, "continuous")]


def _temp_response(temp_c):
    """Skewed parabola, 0 outside [T_MIN, T_MAX], 1 at the optimum."""
    t = np.asarray(temp_c, float)
    lo = (t - T_MIN) / (T_OPT - T_MIN)
    hi = (T_MAX - t) / (T_MAX - T_OPT)
    return np.clip(np.where(t <= T_OPT, lo, hi), 0.0, 1.0)


def light_response(par_umol):
    """Rectangular hyperbola, 0 in the dark, -> 1 at saturation."""
    p = np.maximum(np.asarray(par_umol, float), 0.0)
    return p / (p + PAR_HALF)


class MossIndex:
    """Carbon-balance moss index in [0, 1], advanced one hour at a time.

    Not a published model. See the module docstring: the physiology is
    standard, the aggregation into an index is ours, and nothing here has been
    calibrated against surveyed roofs.
    """

    def __init__(self, n, full=MOSS_FULL):
        self.carbon = np.zeros(int(n), float)      # net carbon over the run
        self.full = float(full)
        self.wet_productive = np.zeros(int(n), float)
        self.dry_bright = np.zeros(int(n), float)
        self.hours = 0.0

    def step(self, wet, poa_w_m2, temp_c, dt_h=1.0):
        """Advance one hour.

        wet       (n,) bool -- is a water film present this hour
        poa_w_m2  (n,) plane-of-array irradiance
        temp_c    (n,) or scalar surface or air temperature
        """
        wet = np.asarray(wet, bool)
        par = np.asarray(poa_w_m2, float) * PAR_PER_W
        f_t = _temp_response(temp_c)

        # hydrated: photosynthesis minus respiration, both temperature-scaled
        resp = RESP_20 * Q10 ** ((np.asarray(temp_c, float) - 20.0) / 10.0)
        net = light_response(par) * f_t - resp * f_t
        gain = np.where(wet, net, 0.0)

        # desiccated and bright: photoinhibition, the only term the sun adds
        loss = np.where(~wet, -PHOTOINHIB * light_response(par), 0.0)

        self.carbon = np.maximum(self.carbon + (gain + loss) * dt_h, 0.0)
        self.wet_productive += np.where(wet & (net > 0), dt_h, 0.0)
        self.dry_bright += np.where(~wet & (par > PAR_HALF), dt_h, 0.0)
        self.hours += dt_h
        return self.index

    def run_series(self, wet, poa_w_m2, temp_c, dt_h=1.0):
        """Advance over a whole (n_patches, n_hours) block at once.

        Same bargain as MouldIndex.run_series, and the same guarantee: a test
        asserts it matches step() hour by hour. Only the carbon accumulator is
        recursive here, because of its floor at zero -- a long desiccated
        spell must not be able to drive the balance negative and then be
        repaid by the next wet week. Everything else is computed over the
        whole block, which leaves two numpy calls an hour.
        """
        wet = np.asarray(wet, bool)
        if wet.ndim != 2:
            raise ValueError("run_series expects (n_patches, n_hours) arrays")
        par = np.asarray(poa_w_m2, float) * PAR_PER_W
        lr = light_response(par)
        f_t = _temp_response(temp_c)
        resp = RESP_20 * Q10 ** ((np.asarray(temp_c, float) - 20.0) / 10.0)

        net = lr * f_t - resp * f_t                 # hydrated: photosynthesis
        delta = np.where(wet, net, -PHOTOINHIB * lr)  # desiccated: photoinhibition

        self.wet_productive += (wet & (net > 0)).sum(axis=1) * dt_h
        self.dry_bright += ((~wet) & (par > PAR_HALF)).sum(axis=1) * dt_h
        del par, lr, f_t, resp, net

        for h in range(delta.shape[1]):
            self.carbon = np.maximum(self.carbon + delta[:, h] * dt_h, 0.0)
        self.hours += delta.shape[1] * dt_h
        return self.index

    @property
    def carbon_per_year(self):
        """Net carbon gain per year -- the model's primary output.

        This is the quantity to compare between surfaces. It is a rate, so it
        does not depend on how long the simulation ran, and its ratios do not
        depend on the MOSS_FULL scale constant either.
        """
        return self.carbon * (8760.0 / max(self.hours, 1e-9))

    def index(self, years=1.0):
        """Cover after `years` at the rate just simulated, 0 bare to 1 full."""
        return 1.0 - np.exp(-self.carbon_per_year * years / self.full)

    def years_to(self, level=ESTABLISHED):
        """Years to reach a given cover. inf where nothing accumulates."""
        return years_to_cover(self.carbon_per_year, level, self.full)


def years_to_cover(carbon_per_year, level=ESTABLISHED, full=MOSS_FULL):
    """Years to reach `level` cover at a steady carbon rate; inf at or below 0.

    Kept as a free function so that code aggregating a surface from its patches
    can average the *rate* and then convert once, rather than averaging years.
    Years is a reciprocal of the rate, so the two orders disagree -- and badly,
    because a single dead patch sends its year count to infinity and takes the
    surface mean with it. Averaging the rate is also the physically meaningful
    one: carbon per year is extensive and adds, years to cover does not.
    """
    c = np.asarray(carbon_per_year, float)
    out = np.full(c.shape, np.inf, float)
    ok = c > 0
    out[ok] = -full * np.log(1.0 - level) / c[ok]
    return out if out.ndim else float(out)


def moss_band(index):
    i = np.asarray(index, float)
    out = np.full(i.shape, MOSS_BANDS[-1][1], dtype=object)
    for thr, name in reversed(MOSS_BANDS):
        out[i < thr] = name
    return str(out.item()) if out.ndim == 0 else out
