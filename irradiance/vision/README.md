# Roof-photo screening

`moss_vision.py` looks through photographs of a roof and marks tiles that look
mossy or damp — the picture-side counterpart to the hours-wet field the engine
solves.

```bash
pip install -r ../requirements-vision.txt
python moss_vision.py --images /path/to/photos
#  -> engine/results/vision/vision_tiles.csv, vision_by_image.csv, overlay PNGs
```

## How it works

Two stages, because one was not enough.

1. **Roof gate.** CLIP scores each 224 px tile against roof prompts versus
   not-roof prompts (sky, foliage, siding, ground). Tiles below `ROOF_GATE =
   0.85` are dropped before anything else runs.
2. **Condition.** The surviving tiles are scored against moss / damp / clean
   prompts, and separately by **roof-relative excess green** — ExG minus the
   median ExG of that image's own roof tiles.

A tile is called moss only when both agree.

## What is actually known about how well it works

Measured on 20 photographs of House 1, 3,060 tiles:

| | |
|---|---|
| tiles passing the roof gate | 295 (10%) |
| labelled moss | 24 |
| labelled damp | 96 |
| CLIP vs green, rank correlation | **r = +0.114** |
| CLIP vs green, Jaccard agreement | **17%** |

**The two signals barely agree.** That is the honest headline, and it is why
the output is a screening list for a human to look at, not a detector.

Two failure modes were found by inspecting overlays, and both are still there:

- **CLIP confuses shingle siding and background conifers with roof.** The gate
  was raised from 0.60 to 0.85 after dark conifers scored up to 1.00 as roof.
  It is better, not fixed.
- **Absolute excess green does not separate moss from vegetation.** Measured:
  foliage tiles mean ExG 0.061, genuine moss tiles 0.087 — overlapping. Worse,
  moss on a brown shingle roof reads *negative* absolute ExG. This is why the
  green channel is roof-relative; without that it is useless here.

Do not quote a moss area from this. Use it to decide which photographs are
worth opening.
