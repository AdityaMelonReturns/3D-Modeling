"""Tests for the biological-degradation models.

The mould half of biogrowth.py implements a PUBLISHED model (VTT /
Hukka-Viitanen as updated by Ojanen et al. 2010), so it can be tested against
published numbers, and most of this file does exactly that.

The moss half is OURS. There is no published curve to check it against, so it
is tested for the structural properties the module claims in its docstring --
chiefly that every comparison it reports is invariant to the one free scale
constant. If that stops being true the module stops being honest, and that is
worth a failing test.
"""
import numpy as np
import pytest

from engine.v3.biogrowth import (
    MouldIndex, MossIndex, critical_rh, mould_max, mould_band, moss_band,
    sky_temperature, surface_temperature, surface_rh, light_response,
    SENSITIVITY, DECLINE, MOSS_FULL, ESTABLISHED, VTT_WEEK_H,
)

WEEK = VTT_WEEK_H


def run_mould(temp, rh, hours, **kw):
    """Hold one surface at constant conditions and return hours to each M."""
    m = MouldIndex(1, **kw)
    trace = np.empty(hours)
    for h in range(hours):
        trace[h] = m.step(temp, rh)[0]
    return trace


def hours_to(trace, level):
    hit = np.nonzero(trace >= level)[0]
    return float(hit[0] + 1) if hit.size else np.inf


# ---------------------------------------------------------------------------
# VTT against published anchors
# ---------------------------------------------------------------------------
class TestCriticalRH:
    def test_published_value_at_20c(self):
        # Hukka & Viitanen give RHcrit = 80.04 % at 20 C.
        assert critical_rh(20.0) == pytest.approx(80.04, abs=0.05)

    def test_floor_above_20c(self):
        assert critical_rh(25.0) == pytest.approx(80.0)
        assert critical_rh(40.0) == pytest.approx(80.0)

    def test_rises_as_it_gets_colder(self):
        # The published cubic has a shallow minimum near 17 C, after which it
        # ticks back up by about 0.001 %RH before the 80 % floor takes over.
        # That is a property of the polynomial, not of this implementation, so
        # monotonicity is only asserted over the range where it is real.
        t = np.array([0.0, 5.0, 10.0, 15.0])
        rh = critical_rh(t)
        assert np.all(np.diff(rh) < 0), "RHcrit must fall as temperature rises"
        assert rh[0] == pytest.approx(100.0, abs=0.5)
        assert critical_rh(17.0) == pytest.approx(80.0, abs=0.1)

    def test_vectorised(self):
        assert critical_rh(np.array([10.0, 30.0])).shape == (2,)


class TestVTTInitiation:
    """These numbers are the whole reason this file exists.

    A widely-circulated secondary source prints the initiation-time formula
    with the reciprocal dropped, which makes mould appear roughly 40,000 times
    too fast. The published anchor below is the guard against that: if anyone
    "simplifies" growth_per_hour back to the printed form, this fails.
    """

    def test_initiation_at_20c_97rh_is_about_one_and_a_half_weeks(self):
        # Hukka & Viitanen fitted this on pine sapwood, which is the
        # "very sensitive" class -- NOT the module default. k11 = 1.0 there,
        # so the default "sensitive" class is legitimately 1.7x slower.
        trace = run_mould(20.0, 97.0, 600, sensitivity="very sensitive")
        h = hours_to(trace, 1.0)
        assert 1.2 * WEEK <= h <= 1.8 * WEEK, (
            f"M=1 reached at {h} h = {h / WEEK:.2f} weeks; "
            "published value is about 1.5 weeks"
        )

    def test_default_class_is_slower_by_its_k_factor(self):
        """The classes must differ only by k11, not by anything accidental."""
        vs = hours_to(run_mould(20.0, 97.0, 900, sensitivity="very sensitive"), 1.0)
        se = hours_to(run_mould(20.0, 97.0, 900, sensitivity="sensitive"), 1.0)
        assert se / vs == pytest.approx(
            SENSITIVITY["very sensitive"]["k11"] / SENSITIVITY["sensitive"]["k11"],
            rel=0.02)

    def test_not_instant(self):
        """The dropped-reciprocal bug reaches M=1 within a single hour."""
        trace = run_mould(20.0, 97.0, 5)
        assert trace[0] < 0.01, (
            "M=1 inside one hour means the reciprocal is missing from "
            "growth_per_hour -- see the comment there"
        )

    def test_m1_to_m3_at_22c_97rh(self):
        # Ojanen et al. 2010: about 1.4 weeks from M=1 to M=3 for pine, which
        # is again the "very sensitive" class.
        trace = run_mould(22.0, 97.0, 900, sensitivity="very sensitive")
        gap = hours_to(trace, 3.0) - hours_to(trace, 1.0)
        assert 1.0 * WEEK <= gap <= 1.9 * WEEK, f"{gap / WEEK:.2f} weeks"

    def test_wetter_is_faster(self):
        h = [hours_to(run_mould(20.0, rh, 4000), 1.0) for rh in (85.0, 90.0, 97.0)]
        assert h[0] > h[1] > h[2]

    def test_warmer_is_faster(self):
        h = [hours_to(run_mould(t, 97.0, 4000), 1.0) for t in (5.0, 12.0, 20.0)]
        assert h[0] > h[1] > h[2]


class TestMouldCeiling:
    def test_saturated_ceiling_is_six(self):
        p = SENSITIVITY["very sensitive"]
        mx = mould_max(100.0, 20.0, p["A"], p["B"], p["C"], p["rh_min"])
        assert mx == pytest.approx(6.0)        # A + B - C = 1 + 7 - 2

    def test_ceiling_at_rh_min_is_A(self):
        p = SENSITIVITY["very sensitive"]
        mx = mould_max(80.0, 20.0, p["A"], p["B"], p["C"], p["rh_min"])
        assert mx == pytest.approx(p["A"])

    def test_index_never_exceeds_six(self):
        trace = run_mould(25.0, 100.0, 3000, sensitivity="very sensitive")
        assert trace.max() <= 6.0 + 1e-9

    def test_resistant_grows_slower_than_sensitive(self):
        a = run_mould(20.0, 97.0, 3000, sensitivity="very sensitive")[-1]
        b = run_mould(20.0, 97.0, 3000, sensitivity="sensitive")[-1]
        c = run_mould(20.0, 97.0, 3000, sensitivity="resistant")[-1]
        assert a > b > c, (a, b, c)


class TestNoGrowthBelowCritical:
    def test_dry_surface_never_grows(self):
        trace = run_mould(20.0, 79.0, 2000)
        assert trace.max() == 0.0

    def test_frozen_surface_never_grows(self):
        trace = run_mould(-5.0, 100.0, 2000)
        assert trace.max() == 0.0

    def test_too_hot_never_grows(self):
        trace = run_mould(55.0, 100.0, 2000)
        assert trace.max() == 0.0


class TestDecline:
    """Three bands: fast for 6 h, flat to 24 h, slow after."""

    @staticmethod
    def decline_from(start_m, dry_hours):
        m = MouldIndex(1)
        while m.M[0] < start_m:
            m.step(22.0, 98.0)
        m.M[:] = start_m
        for _ in range(dry_hours):
            m.step(20.0, 50.0)
        return m.M[0]

    def test_bands_have_the_published_shape(self):
        at6 = self.decline_from(3.0, 6)
        at24 = self.decline_from(3.0, 24)
        at168 = self.decline_from(3.0, 168)
        assert at6 < 3.0, "should fall in the first 6 hours"
        assert at24 == pytest.approx(at6, abs=1e-6), "flat between 6 h and 24 h"
        assert at168 < at24, "slow decline resumes after 24 h"

    def test_decline_is_slower_than_growth(self):
        grew = run_mould(22.0, 98.0, 168)[-1]
        fell = 3.0 - self.decline_from(3.0, 168)
        assert fell < grew

    def test_never_negative(self):
        assert self.decline_from(0.3, 5000) >= 0.0

    def test_decline_class_scales_the_loss(self):
        def loss(cls):
            m = MouldIndex(1, decline=cls)
            m.M[:] = 3.0
            for _ in range(500):
                m.step(20.0, 50.0)
            return 3.0 - m.M[0]
        assert loss("significant") > loss("relevant") > loss("negligible")

    def test_peak_is_remembered_after_decline(self):
        m = MouldIndex(1)
        for _ in range(1000):
            m.step(22.0, 98.0)
        high = m.M[0]
        for _ in range(3000):
            m.step(20.0, 40.0)
        assert m.M[0] < high
        assert m.peak[0] == pytest.approx(high)


class TestMouldPlumbing:
    def test_rejects_unknown_classes(self):
        with pytest.raises(ValueError, match="sensitivity"):
            MouldIndex(1, sensitivity="plywood-ish")
        with pytest.raises(ValueError, match="decline"):
            MouldIndex(1, decline="rapid")

    def test_vectorises_over_surfaces(self):
        m = MouldIndex(3)
        out = m.step(np.array([20.0, 20.0, -5.0]), np.array([98.0, 50.0, 98.0]))
        assert out.shape == (3,)
        assert out[0] > 0 and out[1] == 0 and out[2] == 0

    def test_bands_are_ordered(self):
        assert mould_band(0.0) != mould_band(3.0) != mould_band(6.0)
        assert isinstance(mould_band(2.0), str)


# ---------------------------------------------------------------------------
# Surface energy balance
# ---------------------------------------------------------------------------
class TestSurfaceState:
    def test_clear_sky_is_colder_than_air(self):
        # sky_temperature returns KELVIN, as its docstring says.
        assert sky_temperature(10.0, 60.0) < 10.0 + 273.15

    def test_humid_sky_is_warmer_than_dry_sky(self):
        assert sky_temperature(10.0, 95.0) > sky_temperature(10.0, 40.0)

    def test_night_surface_overcools_under_open_sky(self):
        """The Kunzel mechanism: an unshaded surface radiates to space."""
        t = surface_temperature(0.0, 8.0, 70.0, 1.0, svf=1.0)
        assert t < 8.0, "open sky at night must drive the surface below air"

    def test_sheltered_surface_overcools_less(self):
        open_sky = surface_temperature(0.0, 8.0, 70.0, 1.0, svf=1.0)
        under_tree = surface_temperature(0.0, 8.0, 70.0, 1.0, svf=0.2)
        assert under_tree > open_sky

    def test_wind_pulls_surface_towards_air(self):
        calm = surface_temperature(0.0, 8.0, 70.0, 0.0, svf=1.0)
        windy = surface_temperature(0.0, 8.0, 70.0, 10.0, svf=1.0)
        assert abs(windy - 8.0) < abs(calm - 8.0)

    def test_sun_warms_the_surface_above_air(self):
        assert surface_temperature(800.0, 20.0, 50.0, 1.0, svf=1.0) > 20.0

    def test_cold_surface_reads_higher_rh_than_the_air(self):
        """Why overcooling matters: same vapour, colder skin, higher RH."""
        assert surface_rh(5.0, 10.0, 80.0) > 80.0

    def test_warm_surface_reads_lower_rh(self):
        assert surface_rh(15.0, 10.0, 80.0) < 80.0

    def test_surface_rh_is_capped_at_100(self):
        assert surface_rh(-5.0, 15.0, 95.0) <= 100.0

    def test_wet_film_pins_surface_to_saturation(self):
        assert surface_rh(5.0, 10.0, 40.0, film_present=True) == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# Moss -- structural properties, not calibration
# ---------------------------------------------------------------------------
def run_moss(hours, wet, poa, temp, full=MOSS_FULL):
    m = MossIndex(1, full=full)
    for h in range(hours):
        m.step(np.array([wet(h)]), np.array([poa(h)]), temp)
    return m


class TestMossBehaviour:
    def test_a_surface_that_is_never_wet_never_grows(self):
        """Poikilohydry: no water film, no carbon fixed, however bright."""
        m = run_moss(2000, lambda h: False, lambda h: 400.0, 12.0)
        assert m.carbon_per_year[0] == 0.0
        assert np.isinf(m.years_to()[0])

    def test_wet_and_dim_still_grows(self):
        """Moss on a roof is hydration-limited, not light-limited."""
        m = run_moss(2000, lambda h: True, lambda h: 25.0, 12.0)
        assert m.carbon_per_year[0] > 0.0

    def test_more_wet_hours_means_more_carbon(self):
        a = run_moss(4000, lambda h: h % 4 == 0, lambda h: 60.0, 12.0)
        b = run_moss(4000, lambda h: h % 2 == 0, lambda h: 60.0, 12.0)
        assert b.carbon_per_year[0] > a.carbon_per_year[0]

    def test_light_helps_while_hydrated(self):
        """Sun is NOT purely harmful, and the module must not claim it is.

        Holding wet hours fixed, a brighter surface fixes more carbon, because
        a hydrated moss photosynthesises. What makes a sunny roof clean is that
        sun removes the water -- a coupling that lives in the water balance,
        not here. An earlier draft of the module comment got this backwards.
        """
        dim = run_moss(4000, lambda h: h % 3 == 0, lambda h: 20.0, 12.0)
        bright = run_moss(4000, lambda h: h % 3 == 0, lambda h: 900.0, 12.0)
        assert bright.carbon_per_year[0] > dim.carbon_per_year[0]

    def test_light_saturates_so_the_gain_is_bounded(self):
        """PAR_HALF is low, so beyond a dim threshold more sun buys little."""
        a = run_moss(4000, lambda h: h % 3 == 0, lambda h: 150.0, 12.0)
        b = run_moss(4000, lambda h: h % 3 == 0, lambda h: 900.0, 12.0)
        assert b.carbon_per_year[0] / a.carbon_per_year[0] < 1.15

    def test_light_hurts_while_desiccated(self):
        """The other sign: bright dry hours damage a moss that cannot use them."""
        m = MossIndex(1)
        m.carbon[:] = 500.0
        for _ in range(500):
            m.step(np.array([False]), np.array([900.0]), 12.0)
        assert m.carbon[0] < 500.0

    def test_drying_beats_the_photosynthesis_it_costs(self):
        """The coupled claim: trading wet hours for bright ones is a net loss.

        A surface wet 1 hour in 2 but dim, against one wet 1 hour in 6 but
        bright -- the drier surface must come out cleaner, or the article's
        central finding does not follow from the model.
        """
        shaded_wet = run_moss(6000, lambda h: h % 2 == 0, lambda h: 30.0, 12.0)
        sunny_dry = run_moss(6000, lambda h: h % 6 == 0, lambda h: 600.0, 12.0)
        assert sunny_dry.carbon_per_year[0] < shaded_wet.carbon_per_year[0]

    def test_carbon_never_goes_negative(self):
        m = run_moss(3000, lambda h: False, lambda h: 1000.0, 20.0)
        assert m.carbon[0] >= 0.0

    def test_light_response_saturates(self):
        assert light_response(10_000.0) == pytest.approx(light_response(50_000.0), rel=0.02)
        assert light_response(0.0) == pytest.approx(0.0)

    def test_respiration_beats_photosynthesis_when_hot_and_dark(self):
        warm_dark = run_moss(2000, lambda h: True, lambda h: 0.0, 28.0)
        assert warm_dark.carbon_per_year[0] == 0.0

    def test_rate_is_independent_of_run_length(self):
        """carbon_per_year is a rate, so doubling the run must not change it."""
        short = run_moss(2000, lambda h: h % 3 == 0, lambda h: 50.0, 12.0)
        long = run_moss(4000, lambda h: h % 3 == 0, lambda h: 50.0, 12.0)
        assert long.carbon_per_year[0] == pytest.approx(
            short.carbon_per_year[0], rel=0.02)


class TestMossScaleInvariance:
    """MOSS_FULL is the model's single uncalibrated constant.

    The module's defence is that every comparison it publishes is a ratio, and
    ratios cancel it. These tests hold the module to that.
    """

    def test_carbon_rate_does_not_depend_on_the_constant(self):
        a = run_moss(2000, lambda h: h % 2 == 0, lambda h: 60.0, 12.0, full=1000.0)
        b = run_moss(2000, lambda h: h % 2 == 0, lambda h: 60.0, 12.0, full=99.0)
        assert a.carbon_per_year[0] == pytest.approx(b.carbon_per_year[0])

    def test_ratio_between_surfaces_does_not_depend_on_the_constant(self):
        def ratio(full):
            north = run_moss(3000, lambda h: h % 2 == 0, lambda h: 40.0, 12.0, full=full)
            south = run_moss(3000, lambda h: h % 5 == 0, lambda h: 400.0, 12.0, full=full)
            return north.carbon_per_year[0] / south.carbon_per_year[0]
        assert ratio(1000.0) == pytest.approx(ratio(37.0), rel=1e-9)

    def test_years_to_scales_linearly_with_the_constant(self):
        a = run_moss(2000, lambda h: True, lambda h: 50.0, 12.0, full=1000.0)
        b = run_moss(2000, lambda h: True, lambda h: 50.0, 12.0, full=2000.0)
        assert b.years_to()[0] == pytest.approx(2.0 * a.years_to()[0], rel=1e-9)

    def test_index_is_bounded(self):
        m = run_moss(2000, lambda h: True, lambda h: 50.0, 12.0)
        assert 0.0 <= m.index(0.01)[0] < m.index(100.0)[0] <= 1.0

    def test_years_to_established_matches_the_index(self):
        m = run_moss(2000, lambda h: True, lambda h: 50.0, 12.0)
        yrs = m.years_to(ESTABLISHED)[0]
        assert m.index(yrs)[0] == pytest.approx(ESTABLISHED, rel=1e-6)

    def test_bands_are_strings(self):
        assert isinstance(moss_band(0.5), str)
