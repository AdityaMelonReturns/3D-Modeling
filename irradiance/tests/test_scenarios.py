"""Tests for the five-house comparison.

The point of the scenario set is that it is CONTROLLED: one building, one
site, one weather year, and only the surroundings differ. If that control
silently breaks -- someone nudges a roof pitch in one scenario, or the ridge
stops running east-west -- the headline comparison stops meaning anything
while still producing a tidy table. These tests guard the control, and then
check the findings the article states actually hold in the committed results.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.v3 import scenarios

SCENARIOS = scenarios.all_scenarios()

RESULTS = Path(__file__).resolve().parents[1] / "engine" / "results" / "scenarios"
SUMMARY = RESULTS / "scenario_summary.csv"
SURFACES = RESULTS / "scenario_surfaces.csv"
SCENE = RESULTS / "scenario_scene.json"

needs_results = pytest.mark.skipif(
    not SURFACES.exists(),
    reason="run engine/v3/run_scenarios.py first (results are not committed)")


@pytest.fixture(scope="module")
def surf():
    return pd.read_csv(SURFACES)


@pytest.fixture(scope="module")
def doc():
    return json.loads(SCENE.read_text())


# ---------------------------------------------------------------------------
# The control
# ---------------------------------------------------------------------------
class TestScenarioSet:
    def test_there_are_five(self):
        assert len(SCENARIOS) == 5

    def test_keys_are_unique_and_lettered(self):
        keys = [s["key"] for s in SCENARIOS]
        assert keys == ["A", "B", "C", "D", "E"]

    def test_every_scenario_states_its_question(self):
        for s in SCENARIOS:
            assert s["question"].strip(), s["key"]

    def test_the_building_is_identical_except_for_its_eaves(self):
        """Scenario C changes the overhang on purpose. Nothing else may move.

        The overhang is the intervention being tested in C, so it is the one
        building field allowed to differ. Every other dimension must match the
        control, or the five houses are not the same house.
        """
        base = dict(SCENARIOS[0]["building"])
        for s in SCENARIOS[1:]:
            b = dict(s["building"])
            for field in base:
                if field == "eave_depth":
                    continue
                assert b[field] == base[field], (
                    f"scenario {s['key']} changed building.{field}: "
                    f"{b[field]} vs {base[field]}")

    def test_only_scenario_c_changes_the_eaves(self):
        depths = {s["key"]: s["building"]["eave_depth"] for s in SCENARIOS}
        assert depths["C"] > depths["A"]
        assert {depths[k] for k in "ABDE"} == {depths["A"]}

    def test_ridge_runs_east_west(self):
        """The whole north-south finding depends on this."""
        for s in SCENARIOS:
            assert s["building"]["ridge_azimuth"] == 90.0, s["key"]

    def test_scenario_a_is_an_empty_control(self):
        a = SCENARIOS[0]
        assert not a.get("trees") and not a.get("neighbours") and not a.get("awnings")

    def test_each_scenario_differs_from_the_control_somehow(self):
        for s in SCENARIOS[1:]:
            assert (s.get("trees") or s.get("neighbours") or s.get("awnings")
                    or s["building"]["eave_depth"] != SCENARIOS[0]["building"]["eave_depth"]), s["key"]

    def test_nothing_is_planted_inside_the_house(self):
        b = SCENARIOS[0]["building"]
        hx, hy = b["length"] / 2, b["width"] / 2
        for s in SCENARIOS:
            for t in s.get("trees", []):
                x, y = t["position"][0], t["position"][1]
                assert abs(x) > hx or abs(y) > hy, (s["key"], t)

    def test_trees_have_a_canopy_profile(self):
        for s in SCENARIOS:
            for t in s.get("trees", []):
                assert t["profile"] in {"evergreen", "deciduous", "shrub"}, t
                assert t["height"] > 0 and t["canopy_radius"] > 0

    def test_neighbours_clear_the_house(self):
        for s in SCENARIOS:
            for n in s.get("neighbours", []):
                xs = [p[0] for p in n["footprint"]]
                assert min(abs(x) for x in xs) > SCENARIOS[0]["building"]["length"] / 2

    def test_one_site_and_one_year(self):
        assert set(scenarios.SITE) >= {"lat", "lon", "tz", "alt"}
        assert 1990 <= scenarios.YEAR <= 2030


# ---------------------------------------------------------------------------
# The committed results
# ---------------------------------------------------------------------------
@needs_results
class TestResults:
    def test_every_scenario_solved(self, surf):
        assert set(surf.scenario) == {"A", "B", "C", "D", "E"}

    def test_each_scenario_has_the_same_surfaces(self, surf):
        per = surf.groupby("scenario").surface.apply(lambda s: tuple(sorted(s)))
        assert per.nunique() == 1, "the five houses no longer have the same faces"

    def test_the_two_roof_slopes_face_north_and_south(self, surf):
        roofs = surf[surf.kind == "roof"]
        for key, g in roofs.groupby("scenario"):
            az = sorted(g.azimuth_deg)
            assert az == pytest.approx([0.0, 180.0], abs=1.0), (key, az)

    def test_north_slope_is_wetter_in_every_scenario(self, surf):
        """The article's central claim, checked against the actual output."""
        r = surf[surf.kind == "roof"]
        for key, g in r.groupby("scenario"):
            n = g[g.azimuth_deg < 90].hours_wet_mean.iloc[0]
            s = g[g.azimuth_deg > 90].hours_wet_mean.iloc[0]
            assert n > s, f"{key}: north {n} not wetter than south {s}"

    def test_the_north_south_gap_is_stable_across_scenarios(self, surf):
        """It varies by single-digit percent while total sun varies by a quarter.

        This is the finding the whole page rests on, so it gets a test.
        """
        r = surf[surf.kind == "roof"]
        gaps = []
        for key, g in r.groupby("scenario"):
            n = g[g.azimuth_deg < 90].hours_wet_mean.iloc[0]
            s = g[g.azimuth_deg > 90].hours_wet_mean.iloc[0]
            gaps.append(n - s)
        spread = (max(gaps) - min(gaps)) / np.mean(gaps)
        assert spread < 0.15, f"gap spread {spread:.0%} across scenarios: {gaps}"

    def test_south_slope_gets_more_sun_than_north(self, surf):
        r = surf[surf.kind == "roof"]
        for key, g in r.groupby("scenario"):
            n = g[g.azimuth_deg < 90].kwh_m2_mean.iloc[0]
            s = g[g.azimuth_deg > 90].kwh_m2_mean.iloc[0]
            assert s > n * 1.5, f"{key}: south {s} vs north {n}"

    def test_wetter_surfaces_grow_more_moss(self, surf):
        """Inside one scenario, moss must track wetness, not sunlight."""
        if "moss_carbon_yr" not in surf:
            pytest.skip("results predate the biology models")
        for key, g in surf.groupby("scenario"):
            rho = g.hours_wet_mean.corr(g.moss_carbon_yr, method="spearman")
            assert rho > 0.7, f"{key}: moss vs wetness rank correlation {rho:.2f}"

    def test_mould_index_stays_in_range(self, surf):
        if "mould_peak" not in surf:
            pytest.skip("results predate the biology models")
        assert surf.mould_peak.between(0.0, 6.0).all()

    def test_planting_trees_costs_sunlight(self, surf):
        """B and D have trees; both must lose sun against the open lot."""
        def envelope_sun(key):
            g = surf[(surf.scenario == key) & surf.kind.isin(["wall", "gable", "roof"])]
            return np.average(g.kwh_m2_mean, weights=g.area_m2)
        a = envelope_sun("A")
        assert envelope_sun("B") < a
        assert envelope_sun("D") < a

    def test_deep_eaves_dry_the_house_by_far_the_most(self, surf):
        """The article's bolded claim, in the form that is actually true.

        An earlier draft said eaves were the ONLY intervention that dried the
        house. They are not: the single tree in B also takes about 38 hours
        off, roughly 2%. What is true, and what the article now says, is that
        the eaves are an order of magnitude larger -- so the test compares
        magnitudes rather than signs.
        """
        def envelope_wet(key):
            g = surf[(surf.scenario == key) & surf.kind.isin(["wall", "gable", "roof"])]
            return np.average(g.hours_wet_mean, weights=g.area_m2)
        a = envelope_wet("A")
        eaves = a - envelope_wet("C")
        assert eaves > 0, "deep eaves should reduce wetness"
        for key in ("B", "D", "E"):
            other = a - envelope_wet(key)
            assert eaves > 3 * max(other, 0.0), (
                f"{key} dried the house by {other:.0f} h against the eaves' "
                f"{eaves:.0f} h; the article's claim needs revisiting")

    def test_tall_neighbours_are_worst_on_both_counts(self, surf):
        def env(key, col):
            g = surf[(surf.scenario == key) & surf.kind.isin(["wall", "gable", "roof"])]
            return np.average(g[col], weights=g.area_m2)
        assert env("E", "kwh_m2_mean") == min(env(k, "kwh_m2_mean") for k in "ABCDE")
        assert env("E", "hours_wet_mean") == max(env(k, "hours_wet_mean") for k in "ABCDE")


@needs_results
class TestSceneJSON:
    def test_has_everything_the_article_page_reads(self, doc):
        assert {"site", "year", "sun_paths", "scenarios"} <= set(doc)
        assert len(doc["scenarios"]) == 5

    def test_sun_paths_cover_three_seasons(self, doc):
        assert {"jun", "mar", "dec"} <= set(doc["sun_paths"])
        for key, p in doc["sun_paths"].items():
            assert len(p["az"]) == len(p["el"]) == len(p["hour"])

    def test_solar_noon_elevation_matches_the_latitude(self, doc):
        """June and December noon must bracket the declination correctly."""
        lat = doc["site"]["lat"]
        jun = max(doc["sun_paths"]["jun"]["el"])
        dec = max(doc["sun_paths"]["dec"]["el"])
        assert jun == pytest.approx(90 - lat + 23.44, abs=1.5)
        assert dec == pytest.approx(90 - lat - 23.44, abs=1.5)

    def test_every_surface_carries_the_fields_the_page_colours_by(self, doc):
        for sc in doc["scenarios"]:
            for s in sc["surfaces"]:
                assert {"sun", "wet", "moss", "mould", "az", "tilt"} <= set(s)

    def test_roof_names_the_page_hardcodes_exist(self, doc):
        for sc in doc["scenarios"]:
            names = {s["name"] for s in sc["surfaces"]}
            assert {"house_roofA", "house_roofB"} <= names
