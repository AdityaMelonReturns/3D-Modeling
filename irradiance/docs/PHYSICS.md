# The physics, in full

Every formula the pipeline uses, the angle conventions behind them, and the
value of every constant. Written so the numbers can be checked rather than
taken on trust.

Each section names the file it lives in and the test that guards it.

---

## 1. Angle conventions

Everything is in **ENU**: x east, y north, z up. Get this wrong and north and
south roofs swap, which is the one comparison the project exists to make.

| Symbol | Meaning | Convention |
|---|---|---|
| **α** | surface azimuth | degrees clockwise from **north**. 0 = N, 90 = E, 180 = S, 270 = W |
| **β** | surface tilt | degrees from horizontal. 0 = flat roof, 90 = vertical wall |
| **Z** | solar zenith | degrees from vertical. 0 = overhead, 90 = horizon |
| **γ<sub>s</sub>** | solar azimuth | same convention as α |
| **h** | solar altitude | 90 − Z |
| **θ** | angle of incidence | between the sun and the surface normal |
| **ζ** | sky patch zenith angle | 0 at the zenith |
| **γ** | sun-to-patch angle | angular separation of a sky patch from the sun |

The outward surface normal is

```
n = ( sin α · sin β ,  cos α · sin β ,  cos β )
```

so a flat roof gives `n = (0, 0, 1)`, and a south wall (α = 180°, β = 90°)
gives `n = (0, −1, 0)` — pointing south, as it must.

The sun direction uses the same frame:

```
s = ( cos h · sin γs ,  cos h · cos γs ,  sin h )
```

and the angle of incidence is simply `cos θ = s · n`.

→ `engine/v1_v2/geo.py`, guarded by `tests/test_geometry.py::TestOrientation`

---

## 2. Sun

Total irradiance on a patch, every hour, is three separate terms:

```
POA  =  beam  +  sky diffuse  +  ground reflected          [W/m²]
```

Annual energy is the hourly sum ÷ 1000, giving **kWh/m²/yr**.

### 2.1 Beam (direct sunlight)

```
beam = DNI · max(cos θ, 0) · V(s)
```

`V(s)` is 1 if the sun is visible from that patch and 0 if something blocks it
— settled by casting a ray from the patch toward the sun and testing it against
every occluder. Partial transmitters (trees) multiply instead of blocking:
`V = Π τᵢ` over everything the ray passes through.

Sun directions are binned to **2°** before tracing, so the 8,760 hours collapse
to a few hundred distinct directions. Shading geometry does not change
meaningfully inside 2°, and it is what makes a city solve finish in hours.

### 2.2 Sky diffuse — the daylight coefficient method

The sky is not treated as uniform. It is divided into the **145 Tregenza
patches**: seven bands of constant altitude plus a zenith cap.

| Band centre altitude | Patches |
|---|---|
| 6° | 30 |
| 18° | 30 |
| 30° | 24 |
| 42° | 24 |
| 54° | 18 |
| 66° | 12 |
| 78° | 6 |
| zenith cap | 1 |

Each band is 12° tall, so a patch's solid angle is

```
ω = (2π / n_band) · ( sin a₂ − sin a₁ )
```

and the 145 of them sum to **2π steradians exactly** — a complete hemisphere.

Each patch gets a radiance from the **Perez all-weather model** (Perez, Seals &
Michalsky 1993). Relative luminance of a patch at zenith angle ζ, sitting γ
away from the sun:

```
lv(ζ, γ) = [ 1 + a · exp( b / cos ζ ) ] · [ 1 + c · exp( d · γ ) + e · cos²γ ]
```

The first bracket is the **gradation** (how brightness varies with height above
the horizon), the second the **indicatrix** (brightening around the sun). The
five coefficients come from a table of eight sky-clearness bins, each
interpolated as `x = x₁ + x₂·Z + Δ·(x₃ + x₄·Z)`.

The two quantities that pick the bin and interpolate within it:

```
sky clearness    ε = [ (DHI + DNI)/DHI + κZ³ ] / [ 1 + κZ³ ]      κ = 1.041
sky brightness   Δ = DHI · m / I₀                                  (m = air mass)
```

ε runs from 1 (solid overcast) to above 6 (clear blue). Bin edges are
1.065, 1.230, 1.500, 1.950, 2.800, 4.500, 6.200. Bin 1 uses the special forms
for c and d given in the paper, because the linear expression goes unstable
there.

**Δ is clamped to [0.01, 0.6]**, the range Perez fitted. Past ~0.6 the
coefficient `b` turns positive and `exp(b/cos ζ)` inverts the dome, making the
horizon brighter than the zenith by up to eight orders of magnitude. Since the
dome is renormalised to DHI afterwards, an inverted sky conserves energy
perfectly and would never show up in an energy check — it would simply move the
hour's diffuse onto the horizon ring, which is exactly where neighbours and
trees block it. Measured over a synthetic Pacific-Northwest year Δ peaks at
0.44 and never reaches the ceiling, so this is a guard rail, not a correction.

Air mass is Kasten-Young, clipped at the horizon:

```
m = 1 / [ cos Z + 0.50572 · (96.07995 − Z)^−1.6364 ]
```

Whatever shape Perez produces, it is then **normalised so the dome reproduces
the hour's DHI exactly**:

```
L = lv · DHI / Σ ( lv · cos ζ · ω )
```

This is the step that makes total diffuse energy conserved by construction. The
patch's share is then

```
sky diffuse = Σ over 145 patches [ L · max(n · d, 0) · ω · V(d) ]
```

with the same visibility term `V` as the beam. Because the geometry factor
`max(n · d, 0) · ω` does not depend on the hour, it is computed once per
surface and reused for all 8,760 — that is the daylight-coefficient idea, and
it is why this is tractable at all.

### 2.3 Ground reflected

```
ground = GHI · ρ · F_ground          ρ = 0.2 (albedo)
```

`F_ground` is the fraction of the patch's hemisphere occupied by ground, found
by casting **300 cosine-weighted rays** (4,000 in the tests) and counting those
that reach the ground *and* are not intercepted on the way. For an unobstructed
plane this converges on the closed form

```
F_ground = ½ · (1 − cos β)
```

which is 0 for a flat roof and 0.5 for a vertical wall.

> This is where the worst bug in the project lived. The ground was in the
> occluder list and `F_ground` was being measured as "rays *not* blocked" — so
> every ray that found the ground counted as blocked and ground-reflected light
> collapsed to zero. Worth **+105 kWh/m²/yr** on every surface.

→ `engine/v3/solver3.py`, guarded by `tests/test_solver.py` (five orientations
against pvlib, and the view factor against the closed form)

---

## 3. Rain

Rain reaching a surface has **two** components, and the split matters.

```
R_driving = R · max(cos β, 0)  +  (2/9) · v · R^(8/9) · sin β · max(cos(D − α), 0)
            └──── free fall ────┘   └──────────── wind driven ────────────────┘
```

| Symbol | Meaning | Unit |
|---|---|---|
| R | rainfall in the hour, on the horizontal | mm/h |
| v | wind speed at 10 m | m/s |
| D | wind direction, degrees it blows **from** | ° |
| α, β | surface azimuth and tilt | ° |

The wind-driven term is the **ISO 15927-3** driving-rain index. The standard
states it for a *vertical wall*; the `sin β` generalises it to any tilt, and at
β = 90° it reduces exactly to the ISO form.

Two limits make it obvious:

- **flat roof** (β = 0): `R_driving = R`. All free fall, wind direction
  irrelevant.
- **vertical wall** (β = 90): no free fall at all; pure wind-driven, and zero
  on the leeward side where `cos(D − α) < 0`.

> The second bug: the ISO wall formula was being applied to roofs on its own.
> Roofs have barely any azimuth, so `cos(D − α)` was near-arbitrary, and free
> fall was missing entirely. Roofs came out **~6× under-counted**.

Sheltering is handled the same way as sunlight — rain is traced along the
**drop's** path, not straight down. A drop falls at terminal velocity 5 m/s
while being carried sideways at the wind speed, so it arrives along

```
elevation = atan( v_terminal / v_wind )
```

Those directions are binned to 5°. Hours below **0.05 mm** are skipped.

→ `engine/v3/solver3.py`, guarded by `tests/test_moisture.py::TestRainOnATiltedSurface`

---

## 4. Trees

A canopy is not a wall. Each crown is an **analytic ellipsoid** — one quadratic
per ray rather than hundreds of triangles — and it transmits rather than blocks:

```
τ(month) = τ_leaf      during leaf-on
           τ_bare      during leaf-off
```

| Profile | τ in leaf | τ bare | In leaf |
|---|---|---|---|
| evergreen (conifer) | 0.08 | 0.08 | all year — no seasonal change |
| deciduous (broadleaf) | 0.18 | 0.62 | May – October |
| shrub | 0.25 | 0.55 | May – October |
| constant | 0.15 | 0.15 | v2 behaviour, kept for comparison |

Month by month, deciduous runs
`J.62 F.62 M.62 A.62 M.19 J.18 J.18 A.18 S.18 O.18 N.62 D.62`.

A bare broadleaf passing 62% of light against 18% in summer is a large seasonal
swing, and the bare half is the wet half of the year here — so it matters most
exactly where it matters most.

→ `engine/v3/canopy.py`

---

## 5. Wetness — the part that is the point

Rain tells you what lands. **Time of wetness** tells you what rots. They are
not the same, and ranking by the first gets the answer backwards.

An hourly water balance on every patch. `W` is the water film in mm:

```
W ← min( W + R_driving − E , W_max )        W_max = 0.30 mm
wet if W > 0.02 mm
```

Anything above `W_max` runs off. `E` is **Penman** evaporation for a wetted
surface, mm/h:

```
E = Δ/(Δ+γ) · Rn/λ  +  γ/(Δ+γ) · [ 6.43 (1 + 0.536 u) · VPD / λ ] / 24
    └─ radiation ─┘     └──────────── aerodynamic ────────────────┘
```

with

```
es  = 0.6108 · exp( 17.27 T / (T + 237.3) )        Tetens, kPa
Δ   = 4098 · es / (T + 237.3)²                     kPa/K
VPD = es − es · RH/100
Rn  = max( 0.70 · POA − 45 , 0 )                   W/m², then to MJ/m²/h
```

| Constant | Value | What it is |
|---|---|---|
| λ | 2.45 MJ/kg | latent heat of vaporisation |
| γ | 0.0665 kPa/K | psychrometric constant at sea level |
| absorptivity | 0.70 | shortwave absorbed by a weathered surface |
| long-wave loss | 45 W/m² | net radiative loss to the sky |
| W_max | 0.30 mm | film held before run-off |
| wet threshold | 0.02 mm | below this, counted dry |

Wind at the surface is reduced for shelter:

```
u = u₁₀ · sqrt( SVF / 0.5 )
```

Full speed on an exposed vertical wall (SVF ≈ 0.5), about 40% under a deep
eave (SVF ≈ 0.08). First-order, and stated as such — the rigorous answer needs
a wind field.

Reported per patch: **hours wet**, longest unbroken wet spell, number of
wetting events, total evaporation, total driving rain. Bands follow the spirit
of ISO 9223:

| Hours/yr | Band |
|---|---|
| ≤ 250 | dry |
| 250 – 1,000 | occasionally damp |
| 1,000 – 2,500 | frequently damp |
| 2,500 – 4,500 | persistently wet |
| > 4,500 | almost always wet |

### Why this is the whole point

House 1's two roof slopes, same size, same 45° pitch, opposite directions:

| | South (α = 164.5°) | North (α = 344.5°) |
|---|---|---|
| driving rain | **1,247** l/m²/yr | 1,025 l/m²/yr |
| sunlight | 1,466 kWh/m²/yr | 562 kWh/m²/yr |
| **hours wet** | **2,656** | **3,277** |

The south slope catches *more* rain and is wet *621 fewer hours a year*,
because it gets 2.6× the sun and dries between storms. Any index built on
rainfall ranks these two exactly the wrong way round.

→ `engine/v3/moisture.py`, guarded by
`tests/test_moisture.py::TestTimeOfWetness::test_sun_shortens_the_wet_spell`

---

## 6. Which patches are real

A patch centre laid on a roof plane can land **inside** a neighbouring LoD2
solid, because reconstructed solids overlap. Such a patch sees none of the 145
sky patches, so the solver records zero beam, zero diffuse, zero ground
reflection, zero rain and zero wetness. Those zeros are artifacts of the
reconstruction, not measurements of a dark roof.

**The test is `svf == 0`.** A patch that can see no part of a 2π hemisphere is
enclosed; an exposed surface, however deeply shaded, retains some small view.
In Cedar River R1 every one of the 2,487 affected patches has `svf = 0.000`
*and* zero sun *and* zero rain *and* zero wetness simultaneously, so this is an
unambiguous test rather than a threshold that needs tuning.

```
35,972 roof patches
  33,485 valid     (93.1%)
   2,487 buried    (6.9%)   → excluded from every mean and every colour scale

3,256 roof planes
   3,253 carried forward
       3 entirely buried, dropped
     431 partly buried, keep their valid patches
```

Carrying the zeros through did three things:

1. **Biased every area-weighted mean low** by about 7% — the headline sun
   figure moved from 913 to **981 kWh/m²/yr** and wetness from 2,926 to
   **3,153 h/yr** once they were removed.
2. **Anchored every percentile colour scale at zero.** Real wetness spans
   2,564–3,507 h — a 943 h range. With the zeros in, the 2nd percentile is 0,
   so that whole range occupies the top fifth of the ramp and every roof,
   open or sheltered, renders the same alarming red. This is a plotting bug
   that looks exactly like a physics bug, and it was reported as one.
3. **Made a genuinely dark north slope indistinguishable** from a modelling
   artifact.

The physics was re-verified separately and is correct: within narrow
driving-rain bands, brighter patches are **157–291 hours drier** in 5 of 6
bands, and across 546 buildings carrying both slopes the south slope is **289
hours drier** than the north. The raw positive correlation between sun and
wetness (r = +0.70) is a confound — exposed patches catch more sun *and* more
rain, and rain dominates.

→ `engine/v3/validity.py`, guarded by `tests/test_validity.py`

---

## 7. What the field predicts

Hours wet and kWh/m² are intermediate quantities. These are the mechanisms
they feed, and they are **not all the same kind of claim**. Read the status
line under each heading before quoting a number from it.

| | Status |
|---|---|
| 7.2 Mould (VTT) | **Published and calibrated.** Hukka & Viitanen's regression, coefficients unchanged. Validated against published anchors in `tests/test_biogrowth.py`. |
| 7.1 Moss (carbon balance) | **Ours.** Standard bryophyte physiology, but the aggregation into an index is ours and nothing is fitted to surveyed roofs. Ratios are meaningful; absolute years are illustrative. |
| 7.3–7.7 | **Indices built from published thresholds.** They rank surfaces. They do not predict dates. |

### 7.1 Moss and algae

**Status: ours, uncalibrated. Implemented in `engine/v3/biogrowth.py`
(`MossIndex`). Read the ratios, not the years.**

Mosses are **poikilohydric**: they have no roots, no cuticle and no stomata,
and their water content tracks the surface they sit on. A moss fixes carbon
only while it is hydrated, and while it is dry it is metabolically inert —
not dying, just stopped (Proctor et al. 2007 on desiccation tolerance).

That single fact sets the model's shape. The limiting resource on a roof is
not light and not nutrients. It is **hours hydrated**, and those come straight
out of the water balance in §5. So we run a carbon balance over the year and
only let it accumulate on the hours a water film is present:

```
PAR        = 0.45 · 4.57 · POA                    µmol/m²/s from broadband W/m²
f_light    = PAR / (PAR + 50)                     rectangular hyperbola
f_T        = skewed parabola, 0 at 0 °C and 30 °C, 1 at 15 °C
resp       = 0.12 · 2^((T − 20)/10)               Q10 = 2

wet hour:   dC = ( f_light·f_T − resp·f_T ) dt
dry hour:   dC = ( −0.010 · f_light ) dt          photoinhibition only
C          = max(C, 0)
```

| Constant | Value | Source |
|---|---|---|
| PAR fraction | 0.45 of broadband, 4.57 µmol/J | standard conversion |
| half-saturation | 50 µmol/m²/s | bryophyte light saturation is reported 30–270 µmol/m²/s (Glime, *Bryophyte Ecology*, ch. 9); 50 saturates inside that band |
| dark respiration | 0.12 of Pmax at 20 °C | why a permanently sunless wet surface still does not accumulate moss |
| T optimum | 15 °C | reported optima span 0–30 °C with wide scatter; mid-range for temperate roof species |
| photoinhibition | 0.010 /h at saturation | a desiccated moss cannot dissipate absorbed light photochemically |

**Sun enters with both signs, and this is the part people get backwards.**
While the surface is hydrated, light drives photosynthesis and *helps* — and
it saturates fast, so a dim north slope is already near-saturated. While the
surface is desiccated, light only damages. What actually keeps a south-facing
roof clean is therefore **not** that sunlight is hostile to moss. It is that
sunlight removes the water, and the wet hours it removes are worth far more
than the photosynthesis it would have powered. That coupling lives in the
water balance, not in this module.

The model confirms this when you run it: in the five-house set (README,
*Five houses*) the
north slope grows moss 1.15–1.25× faster than the south slope of the *same*
roof, and the gap tracks the 508–551 h wetness gap, not the 2× sunlight gap.

#### The one free constant

`MOSS_FULL = 1000` converts accumulated net carbon into "full cover". We have
no measured moss age for any roof, so **this cannot be fitted**, and
pretending otherwise would be the dishonest move. It is set so a surface in
continuous net gain reaches established cover in about three years, which is
the order the roofing trade quotes locally.

#### Aggregating a surface from its patches

Carbon per year is a rate; years-to-cover is its reciprocal. A surface mean
must therefore average the **rate** over its patches and convert once, never
average the patches' own year counts. The difference is not cosmetic: a patch
with no net gain has an infinite year count, so one dead patch among a hundred
live ones sends the averaged years to infinity while the averaged rate stays
comfortably positive — two columns on the same row saying opposite things.
`biogrowth.years_to_cover` is the single conversion, and `solver3.summarise`
and `run_scenarios` both call it on the area-weighted rate. A surface still
reports infinity when its *rate* is zero, which is the honest reading: nothing
is accumulating there at all.

Everything the model actually claims therefore lives in the **ratios** —
which surface colonises faster, and by how much — because those depend only
on the physiology above and not on this constant at all. `tests/test_biogrowth.py`
holds the module to that: rescale `MOSS_FULL` and every published ratio is
unchanged to machine precision.

#### The legacy index, and why it disagrees

`engine/v3/risk.py` still carries the original screening index:

```
wet   = ramp(hours_wet, 1500, 3000)
shade = 1 − ramp(kWh/m²,  400, 1100)
index = wet · shade · (0.80 + 0.20·ramp(longest_spell_h, 24, 72))
```

It is kept because the city layers were built on it and it is cheap — it needs
only annual totals, not an hourly loop over 36,000 patches. **But it is
wrong in a specific, knowable way, and the two models now disagree by design.**

The `shade` factor penalises sunlight a second time. Sunlight has *already*
reduced `hours_wet` through evaporation in the water balance; multiplying by
`shade` on top of that counts the same physical effect twice. The legacy index
therefore exaggerates the north–south difference, and it will call a shaded
but genuinely dry surface mossy when it is not.

Where the two disagree, **trust `biogrowth.MossIndex`**. The legacy index is a
screening heuristic; keep using it for whole-city triage, and do not quote it
in a comparison between two faces of one roof.

### 7.2 Mould on the envelope — the VTT model

**Status: published and calibrated. Implemented in `engine/v3/biogrowth.py`
(`MouldIndex`). Coefficients unchanged from the source.**

The VTT model (Hukka & Viitanen 1999; updated and extended to more materials
by Ojanen et al., *Thermal Performance of the Exterior Envelopes of Whole
Buildings XI*, ORNL 2010) tracks a **mould index** M from 0 to 6 on a surface,
hour by hour, from surface temperature and surface relative humidity:

| M | Meaning |
|---|---|
| 0 | no growth |
| 1 | some growth detectable only by microscopy |
| 2 | moderate microscopic growth |
| 3 | **visible growth**, under 10% coverage |
| 4 | visible, 10–50% |
| 5 | plentiful, over 50% |
| 6 | very heavy, near-100% coverage |

```
dM/dt = k1(M) · k2(M) · 1 / (168 · t_m)

t_m   = exp( −0.68·ln T − 13.9·ln RH + 0.14·W − 0.33·SQ + 66.02 )     weeks
```

`W` is the wood species term and `SQ` the surface-quality term; both are 0
here. `k1` switches at M = 1 and carries the material sensitivity class. `k2`
is the ceiling term `max(1 − e^(2.3(M − Mmax)), 0)`, which makes growth stall
as M approaches the maximum that humidity allows.

> **The reciprocal in `dM/dt` is load-bearing.** `t_m` is a *time* in weeks,
> so the growth rate is its inverse. A widely-circulated secondary write-up of
> this model prints the rate formula with the reciprocal dropped, which runs
> mould roughly **40,000× too fast** and reaches M = 1 inside a single hour.
> `tests/test_biogrowth.py::TestVTTInitiation` pins the published initiation
> time precisely so that this cannot be reintroduced.

**Critical humidity.** Below `RHcrit` nothing grows, however long you wait:

```
RHcrit = −0.00267 T³ + 0.160 T² − 3.13 T + 100      (T ≤ 20 °C)
       = 80                                          (T > 20 °C)
```

**Decline.** Unlike moss, mould loses index when conditions turn unfavourable,
in three bands — a fast drop for the first 6 h, flat from 6 h to 24 h, then a
slow decline — scaled by a material-dependent coefficient.

**Material classes.** Four sensitivity classes and four decline classes. The
runs here use `sensitive` / `relevant`, mid-range for painted timber and
board. Note that the published ~1.5-week initiation anchor belongs to the
**very sensitive** class (pine sapwood, k1 = 1.0), which is what the original
regression was fitted on; the default class is legitimately 1.7× slower.

#### Surface temperature and surface humidity

VTT needs conditions **at the surface**, not in the air, and on a roof those
differ by a lot. The surface is solved from an energy balance:

```
εσ(T_s⁴ − T_sky⁴)·SVF  +  h(T_s − T_air)  =  α·POA
h      = 5.7 + 3.8·u                                   W/m²K
T_sky  = T_air · ε_sky^0.25,   ε_sky = 1.24 (e/T)^(1/7)   (Brutsaert)
```

Surface RH then follows from the air's vapour pressure read at the surface
temperature, capped at 100%, and pinned to 100% whenever a water film is
present.

**This is the Künzel mechanism**, and it is the reason an open roof is worse
than a sheltered one even before rain is considered. On a clear night a
surface with a high sky view factor radiates to an effective sky temperature
tens of degrees below air, **overcools below the dewpoint, and wets itself
from the air with no rain at all** (Künzel, *Effect of radiation cooling on
façade moisture and microbial growth*, ORNL 2007 — the same mechanism behind
the "tiger pattern" of algal stripes on insulated façades). The five-house run
records 5,500–5,900 overcooled hours a year, and the tall-neighbour scenario
has the most of all.

### 7.3 Timber decay

Decay fungi need free water **and** warmth together. Viitanen's dose-response
work on Scots pine and spruce — which underpins the VTT mould model and the
ASHRAE 160 criteria — puts the practical floor near 5 °C: below that, growth
effectively stops whatever the wetness. Hours wet alone therefore overstates
risk in a cold damp climate, which is precisely this climate.

```
decay_hours = Σ_hours  wet(h) · ramp(T(h), 5 °C, 25 °C)
```

Reported in hours, not as a 0–1 index, so it can be compared against the raw
wet hours it refines. Bands at 150 / 600 / 1,500 h.

### 7.4 Freeze–thaw

Spalling of masonry, render and tile needs the surface to be wet **and** to
cross zero. A dry frost does nothing; a wet mild winter does nothing. What
counts is the number of **transitions**, so 48 hours continuously frozen is
one cycle, not 48.

```
cycles = Σ_hours  wet(h) ∧ (T(h−1) > 0 °C ∧ T(h) ≤ 0 °C)
```

7.2 and 7.3 both need the hourly film series per patch. The city run does not
keep it — 35,972 patches × 8,760 hours would be 2.5 GB — so they run in the
house pipeline, where the arrays are already in memory.

→ `engine/v3/risk.py`, guarded by `tests/test_risk.py`

### 7.5 Solar PV

```
kWp    = area · 0.70 · 0.20 · 1 kW/m²        (STC)
kWh/yr = POA · area · 0.70 · 0.20 · 0.80
```

| Constant | Value | Source |
|---|---|---|
| module efficiency | 0.20 | mono-Si ships at 0.20–0.23; the conservative end |
| performance ratio | 0.80 | inverter, temperature derate, soiling, mismatch, wiring — the standard planning figure for a temperate maritime climate |
| usable fraction | 0.70 | fire-access setbacks, vents, flues, dormers, valleys, edge zone |
| minimum plane | 10 m², 650 kWh/m²/yr | below either, no installer quotes |

POA here is the **shaded** plane-of-array total, so tree and neighbour shading
is already in it — which is the whole reason to compute this from the solved
field rather than from a map of roof areas. Specific yield (kWh per kWp per
year) is `POA × PR`, and lands at 700–1,000 for the Pacific Northwest, which
is the sanity bound the tests assert.

R1: **23.5 MWp** across 168,179 m² of roof, **18.5 GWh/yr**, with 2,436 of
3,253 planes worth quoting.

### 7.6 Rainwater and drainage

The driving-rain total already carries the free-fall term `R·cos β`, so
`wdr × plane area` is the volume arriving on that plane in litres per year,
with tilt accounted for.

```
run-off     = wdr · area · 0.85
harvestable = run-off − events · 0.5 mm · area
peak flow   = max_hourly_rain · area · 0.85 / 3600      l/s
```

0.85 is the usual run-off coefficient for tile and sheet metal; a porous or
deeply textured covering is lower. The 0.5 mm first flush is the diverted
volume per event, carrying dust, moss debris and bird fouling.

**Peak flow is a floor, not a design figure.** An hourly series understates a
true design storm, which is set by a short burst rather than an hour's mean —
use a local rainfall-intensity standard for actual gutter sizing.

R1: **174 Ml/yr** of roof run-off.

### 7.7 UV and coating life

Coatings, sealants, membranes and plastics age with cumulative solar dose, and
manufacturers' accelerated weathering is quoted against total received energy.
About 5% of broadband POA is UV at sea level, so

```
UV dose = POA · 0.05        kWh/m²/yr
```

This is a scaling of POA, so it cannot reorder anything — which is why it
appears in the click panel and gets no map layer of its own. It says which
elevation reaches a repaint first, not when. Bands at 400 / 700 / 1,000
kWh/m²/yr: *sheltered* → *moderate* → *high* → *severe*.

→ `engine/v3/potential.py`, guarded by `tests/test_potential.py`

---

## 8. Weather

| Source | Supplies |
|---|---|
| **PVGIS** typical meteorological year | DNI, GHI, DHI — *when reachable* |
| **Open-Meteo reanalysis**, one real year | DNI, GHI, DHI — fallback, and now the default in practice |
| **Open-Meteo ERA5**, one real year | rain, wind speed, wind direction, temperature, humidity |

> **PVGIS is blocked on some networks outright** — the host refuses the TLS
> connection rather than failing to verify it, so no certificate bundle fixes
> it. Rather than lose the run, `weather3.py` falls back to Open-Meteo's
> reanalysis irradiance for the same year, and **says so on every run**. Check
> the `source` line printed at the top of any result before comparing two
> runs: a PVGIS-TMY run and an Open-Meteo-2023 run are not the same record.
>
> The fallback is in one way an **improvement**. Under PVGIS the irradiance
> came from a *typical* year while rain and wind came from 2023 — the same
> cross-year pairing the note below warns about, left in place for sun. With
> the fallback, every variable comes from one real year.

Every *surface* variable comes from the same real year. This is deliberate:
wind-driven rain is driven by the **correlation** between rain and wind —
storms are windy, fair weather is calm. Pairing a TMY's synthetic wind with a
real year's rain destroys that correlation and under-reports driving rain on
walls by roughly a third.

> The third bug was exactly this: wind and rain were coming from different
> years, so real storms arrived on average winds.

Fetched once, then cached in `cache/`. The simulation year is **2023** — a
365-day year, because 8,760 hours is assumed throughout.

---

## 9. Everything that is approximate

Stated rather than buried:

- **No material absorption or condensation.** Both lengthen wetness, so the
  quoted hours are a **lower bound**.
- **No inter-reflection.** A wall lit by a bright neighbour gets nothing from
  it.
- **Wind shelter is first-order**, scaled by sky view rather than a wind field.
- **145 sky patches** under-resolve the circumsolar peak at low sun: 0.67% of
  daylight hours, 0.33% of annual energy.
- **Sun binned to 2°, rain to 5°.**
- **2,487 of 35,972 R1 patches are buried** inside overlapping LoD2 solids and
  are excluded — see section 6. The exclusion is reported on every run and in
  the viewer's legend; it is never silent.
- **Sections 7.3–7.7 are uncalibrated indices.** They rank surfaces from
  published thresholds. None has been checked against inspection data, and
  none knows the roof material.
- **The moss model (7.1) is ours and is not calibrated.** The physiology is
  standard; the scale constant that converts carbon into "established cover"
  has no field anchor. Quote the ratios between surfaces, never the years.
- **The mould model (7.2) is published and calibrated, but its inputs are
  modelled.** Surface temperature and surface RH come from a one-node energy
  balance with no thermal mass, no material moisture storage and a
  first-order wind term. VTT itself is sound; what it is being fed is an
  approximation, and a roof with real thermal mass will lag it.
- **`risk.py` and `biogrowth.py` disagree about moss on purpose.** See 7.1.
  The legacy index double-counts sunlight. It is kept for whole-city triage
  only.
- **House 1 only:** photo-estimated dimensions, wall directions carry **26°**
  of uncertainty. None of this applies to the city, where geometry is measured.

---

## 10. What is checked automatically

`python -m pytest` — 272 tests, about 40 seconds, no network needed.

| Check | Result |
|---|---|
| Sky dome solid angle | 2π exactly |
| Diffuse energy conserved | < 0.5% annual, < 1% worst hour |
| vs pvlib, 5 orientations | all within 3.4% (worst: north roof) |
| Ground view factor vs ½(1 − cos β) | within 0.04 at 0°, 30°, 60°, 90° |
| Overcast dome never inverts | horizon ring < 35% of diffuse |
| Rain at β = 0 and β = 90 | reduces to free fall / ISO wall form |
| Sun shortens a wet spell | the headline finding, as an assertion |
| Water balance closes | evaporation ≤ rain, always |
| City face mapping | 3,256 surface names reproduce the solver's exactly |
| Ridge stays sharp | median error < 20 kWh/m²/yr per plane |
| Buried patch test is not a tuned threshold | `svf > 1e-9`, and 1e-12 still fails |
| Buried zeros collapse a percentile scale | reproduced, then excluded |
| Moss needs both drivers *(legacy index)* | dry-shaded < 0.05, wet-sunny < 0.05, wet-shaded > 0.9 |
| Moss ranks north above south slope | the House 1 contrast, as an assertion |
| **VTT critical RH at 20 °C** | **80.04%, the published value** |
| **VTT initiation, 20 °C / 97% RH** | **250 h = 1.49 weeks vs ~1.5 published** |
| **VTT M=1 → M=3 at 22 °C** | **1.39 weeks vs ~1.4 published (Ojanen, pine)** |
| **VTT rate is not 40,000× too fast** | **M < 0.01 after one hour — the reciprocal guard** |
| VTT ceiling | 6.00 at saturation, A at RHmin, never exceeds 6 |
| VTT decline has three bands | falls to 6 h, flat 6→24 h, slow after |
| No growth below critical RH, below 0 °C or above 50 °C | index stays exactly 0 |
| Sensitivity classes differ only by their k factor | ratio matches k11 to 2% |
| Surface overcools under open sky | and less under a tree; the Künzel mechanism |
| Cold surface reads higher RH than the air | the reason overcooling matters |
| **Moss ratios are invariant to the free constant** | **rescale `MOSS_FULL`, ratios unchanged to 1e-9** |
| Moss rate is independent of run length | doubling the run changes it < 2% |
| Moss needs hydration, not light | never-wet surface fixes exactly 0 carbon |
| Drying beats the photosynthesis it costs | the coupled claim, as an assertion |
| Five houses are the same house | every building field identical but the eaves |
| Ridge runs east–west in all five | the north–south finding depends on it |
| North slope wetter in every scenario | and the gap varies < 15% across them |
| Eaves dry the house 3× more than anything else | the article's bolded claim |
| Scene JSON carries every field the article colours by | and the roof names it hardcodes |
| Decay ignores cold wet hours | 100 h at 2 °C scores 0.0 |
| Freeze–thaw counts transitions | 48 h frozen = **one** cycle |
| PV: two routes to the same kWh agree | kWp × specific yield = POA × area × PR |
| PV specific yield 700–1,000 kWh/kWp | Pacific Northwest sanity bound |
| Run-off units | 1,000 mm on 1 m² = 1,000 l |
| Harvest never goes negative | a dry year of brief showers |
| uint16 layer round-trip | error < one quantisation step |
| No real value collides with the NODATA sentinel | 10,000 values, 0 collisions |
| Browser ramp tracks matplotlib | within matplotlib's own 256-entry staircase |
