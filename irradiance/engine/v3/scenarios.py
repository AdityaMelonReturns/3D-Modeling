"""Five houses that differ in exactly one thing each.

The city run answers "what is this neighbourhood like". It cannot answer "what
does a tree DO", because every house in it differs in a hundred ways at once.
This is the controlled version: one house, one site, one year of weather, and
five surroundings.

    A  open          nothing around it. The control.
    B  one_tree      a single conifer off the south-west corner.
    C  eaves_awnings no trees; deep eaves and awnings over the south windows.
    D  many_trees    five trees, the sheltered-lot case.
    E  tall_neighbours   three-storey buildings close on the east and west.

The house is identical in all five: same footprint, same pitch, same ridge
line, same materials, same latitude. So every difference in the results is
caused by the surroundings and nothing else, which is what makes the numbers
worth quoting.

The ridge runs east-west on purpose. That gives one slope facing due north and
one due south, which is the comparison the whole study exists to make, and it
means a tree placed to the south shades the good slope rather than the slope
that was already in trouble.

Distances are in metres from the house centre, x east, y north.
"""
from __future__ import annotations

import copy

# ---------------------------------------------------------------- the house
SITE = {"lat": 47.5301, "lon": -122.0326, "tz": "Etc/GMT+8", "alt": 90}
YEAR = 2023

HOUSE = {
    "centre": [0.0, 0.0],
    "length": 12.0,            # along the ridge, so east-west
    "width": 8.0,
    "eave_height": 2.6,
    "ridge_height": 6.0,       # 40.4 degree pitch
    "roof": "gable",
    "ridge_azimuth": 90.0,     # ridge east-west -> slopes face due N and due S
    "eave_depth": 0.3,         # a plain modern eave; scenario C deepens it
}

BASE = {
    "site": SITE,
    "year": YEAR,
    "building": HOUSE,
    "ground_size": 200.0,
    # material classes for the biological models, held constant across all five
    "biology": {"sensitivity": "sensitive", "decline": "relevant",
                "absorptivity": 0.70, "emissivity": 0.90},
}


def _spec(key, name, question, **extra):
    s = copy.deepcopy(BASE)
    s["key"] = key
    s["name"] = name
    s["question"] = question
    s.update(extra)
    return s


def _conifer(id_, x, y, height, radius):
    return {"id": id_, "position": [x, y, 0.0], "height": height,
            "canopy_radius": radius, "profile": "evergreen"}


def _broadleaf(id_, x, y, height, radius):
    return {"id": id_, "position": [x, y, 0.0], "height": height,
            "canopy_radius": radius, "profile": "deciduous"}


def _block(id_, cx, cy, half_x, half_y, height):
    """A neighbouring building as a rectangular footprint at a given height."""
    return {"id": id_, "height": height,
            "footprint": [[cx - half_x, cy - half_y], [cx + half_x, cy - half_y],
                          [cx + half_x, cy + half_y], [cx - half_x, cy + half_y]]}


# ------------------------------------------------------------- the scenarios
def all_scenarios() -> list[dict]:
    return [

        _spec("A", "A - open lot",
              "What does this roof do with nothing around it?"),

        # One tree, close, to the south-west. South-west rather than due south
        # because that is where a tree costs the most: it takes the afternoon,
        # when the roof would otherwise be doing its drying. 7 m from the wall
        # is the distance the trade literature calls too close.
        _spec("B", "B - one tree",
              "One conifer, 7 m off the south-west corner. Does it matter?",
              trees=[_conifer("conifer_SW", -9.0, -7.0, 15.0, 3.5)]),

        # No trees at all. The shading is the building's own: a 0.9 m eave all
        # round instead of 0.3, plus awnings over the south windows. This
        # isolates self-shading from vegetation -- an awning blocks sun without
        # dripping, shedding litter or holding humidity against the wall.
        _spec("C", "C - deep eaves and awnings",
              "Deep eaves and awnings instead of trees. Same shade, no tree?",
              building={**HOUSE, "eave_depth": 0.9},
              awnings=[
                  {"id": "awn_S_left", "anchor": [-3.5, -4.0, 2.2],
                   "azimuth": 180.0, "width": 2.4, "depth": 1.1, "tilt": 12.0},
                  {"id": "awn_S_right", "anchor": [3.5, -4.0, 2.2],
                   "azimuth": 180.0, "width": 2.4, "depth": 1.1, "tilt": 12.0},
                  {"id": "awn_E", "anchor": [6.0, 0.0, 2.2],
                   "azimuth": 90.0, "width": 2.0, "depth": 1.0, "tilt": 12.0},
              ]),

        # Five trees, the mature-lot case: two conifers north, broadleaves
        # south and east. The broadleaves matter because they drop their leaves
        # in October, so the south side gets its winter sun back while the
        # north side stays dark all year.
        _spec("D", "D - several trees",
              "Five mature trees around the house. A sheltered lot.",
              trees=[
                  _conifer("conifer_N", -4.0, 9.0, 17.0, 3.5),
                  _conifer("conifer_NE", 7.0, 8.0, 14.0, 3.0),
                  _broadleaf("maple_S", -6.0, -8.0, 11.0, 4.5),
                  _broadleaf("maple_SE", 8.0, -6.0, 10.0, 4.0),
                  _broadleaf("birch_W", -10.0, 1.0, 9.0, 3.0),
              ]),

        # Two three-storey blocks 6 m clear of the gable ends. Taller than the
        # house and close enough to take the low sun, but with no canopy: they
        # block light without transmitting any, and unlike a tree they also
        # block the SKY, which is what changes the night-time radiation balance.
        _spec("E", "E - tall neighbours",
              "Three-storey buildings 6 m away on both sides.",
              neighbours=[
                  _block("block_E", 15.0, 0.0, 5.0, 7.0, 10.5),
                  _block("block_W", -15.0, 0.0, 5.0, 7.0, 10.5),
              ]),
    ]


def by_key(key: str) -> dict:
    for s in all_scenarios():
        if s["key"] == key.upper():
            return s
    raise KeyError(f"no scenario {key!r}; have {[s['key'] for s in all_scenarios()]}")
