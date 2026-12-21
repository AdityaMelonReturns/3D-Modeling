"""Find moss and standing damp in a photograph of a roof.

    python moss_vision.py --images <dir> [--out ../engine/results/vision]

Why this is here
----------------
Everything else in this repo predicts where a roof stays wet. Nothing checks
it against the roof. This does: it reads the photographs the model was built
from and marks where the moss actually is, so a prediction can be put next to
an observation instead of standing on its own.

How it decides
--------------
Two independent channels, deliberately not blended into one number until the
end, because they fail in different ways and the disagreement is informative.

  CLIP      zero-shot, ViT-B-32 / laion2b. Semantic: it knows what a mossy
            roof looks like, including dark organic staining that is not
            green. It has no idea about geometry and will happily call a
            hedge behind a roofline "moss".

  ExG       excess green, 2G - R - B, the standard vegetation index for RGB
            cameras (Woebbecke et al. 1995). Purely photometric: it cannot be
            fooled by context but it cannot tell moss from a leaf either.

Agreement between a semantic and a photometric channel is good evidence.
Where they disagree, the tile is reported as disputed rather than quietly
averaged away.

What this is not
----------------
Not a trained detector and not validated against labelled ground truth -- we
have no labelled roofs. It is a zero-shot screen whose output is a ranking of
tiles, and it should be read as "look here first", not as a measurement. The
sky and vegetation masks are heuristics and they are stated as such in the
code below rather than hidden.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT / "engine" / "v1_v2"),):
    if p not in sys.path:
        sys.path.insert(0, p)

MODEL, PRETRAINED = "ViT-B-32", "laion2b_s34b_b79k"
TILE = 224          # native CLIP input, so no tile is upsampled
STRIDE = 112        # 50% overlap: a moss patch on a tile boundary still lands
                    # whole inside some tile

# Two stages, not one.
#
# The first version asked "is this moss?" of every tile in the frame and
# produced exactly what you would expect from photographs of a house in a
# garden: it marked the lawn and the conifers. Moss on grass is still grass.
#
# So the gate comes first -- is this tile even a roof -- and the moss question
# is only put to tiles that pass. Within each stage the prompts are pooled in
# groups rather than paired one-to-one, so no decision hinges on one wording,
# and the negatives are chosen to be the things that actually confuse it: a
# hedge behind a roofline, a dark wall in shadow, wet tarmac.
ROOF_PROMPTS = {
    "roof": [
        "the roof of a house, seen from outside",
        "asphalt shingles on a sloping roof",
        "roof tiles seen at an angle",
        "a close view of roofing material",
        "a roof ridge and the shingles either side of it",
    ],
    "not_roof": [
        "a tree with green leaves or needles",
        "a lawn, grass or garden planting",
        "the sky with clouds",
        "painted wall siding on a house",
        "a window, a door or a porch",
        "a road, a driveway or a parked car",
        "a fence, a hedge or a shrub",
    ],
}

CONDITION_PROMPTS = {
    "moss": [
        "a roof covered in green moss",
        "moss growing between roof shingles",
        "thick moss on a neglected roof",
        "green algae and moss staining on roofing",
    ],
    "damp": [
        "a wet roof surface after rain",
        "a dark damp patch on a roof that has not dried",
        "water staining on roof shingles",
    ],
    "clean": [
        "a clean dry asphalt shingle roof",
        "roof tiles in good condition with no growth",
        "a dry sunlit roof surface",
    ],
}


# --------------------------------------------------------------- photometry
def excess_green(rgb):
    """ExG = 2G - R - B on 0-1 channels (Woebbecke et al. 1995).

    Positive where the surface is greener than neutral. Normalised by the
    channel sum first so it does not simply track brightness, which otherwise
    makes every sunlit surface look vegetated.
    """
    a = rgb.astype(np.float32) / 255.0
    s = a.sum(axis=-1, keepdims=True) + 1e-6
    r, g, b = (a / s)[..., 0], (a / s)[..., 1], (a / s)[..., 2]
    return 2 * g - r - b


def darkness(rgb):
    """1 - value, from HSV. A wet surface is darker than the same dry one."""
    return 1.0 - rgb.max(axis=-1).astype(np.float32) / 255.0


def saturation(rgb):
    a = rgb.astype(np.float32)
    mx, mn = a.max(axis=-1), a.min(axis=-1)
    return (mx - mn) / (mx + 1e-6)


def sky_mask(rgb):
    """Rough sky test: bright and blue-dominant.

    A heuristic, and only used to drop tiles, never to make a positive call.
    """
    a = rgb.astype(np.float32) / 255.0
    return (a[..., 2] > 0.45) & (a[..., 2] > a[..., 0] + 0.04) & (a.mean(-1) > 0.45)


# ------------------------------------------------------------------- tiling
def tiles(img, tile=TILE, stride=STRIDE):
    """Top-left corners of every tile that fits, plus the grid shape."""
    w, h = img.size
    xs = list(range(0, max(w - tile, 0) + 1, stride)) or [0]
    ys = list(range(0, max(h - tile, 0) + 1, stride)) or [0]
    return xs, ys


def _bank(model, tokenizer, prompts, device):
    """Normalised text features for one prompt group, plus the owner index."""
    import torch

    classes = list(prompts)
    flat, owner = [], []
    for ci, c in enumerate(classes):
        flat += prompts[c]
        owner += [ci] * len(prompts[c])
    with torch.no_grad():
        f = model.encode_text(tokenizer(flat).to(device))
        f = f / f.norm(dim=-1, keepdim=True)
    return f, np.array(owner), classes


def _pool(feats, bank, owner, classes, prefix):
    """Softmax over a prompt bank, pooled back into its classes."""
    p = (100.0 * feats @ bank.T).softmax(dim=-1).cpu().numpy()
    return {f"{prefix}{c}": p[:, owner == ci].sum(axis=1)
            for ci, c in enumerate(classes)}


def score_image(path, clip, device="cpu", tile=TILE, stride=STRIDE, batch=64):
    """Per-tile scores for one photograph: roof gate, then condition."""
    import torch

    model, preprocess, roof_b, cond_b = clip
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    arr = np.asarray(img)
    xs, ys = tiles(img, tile, stride)

    crops, meta = [], []
    for y in ys:
        for x in xs:
            patch = arr[y:y + tile, x:x + tile]
            if patch.shape[0] < tile or patch.shape[1] < tile:
                continue
            meta.append(dict(x=x, y=y,
                             sky_frac=float(sky_mask(patch).mean()),
                             exg=float(np.mean(excess_green(patch))),
                             dark=float(np.mean(darkness(patch))),
                             sat=float(np.mean(saturation(patch)))))
            crops.append(preprocess(Image.fromarray(patch)))

    if not crops:
        return pd.DataFrame()

    cols = {}
    with torch.no_grad():
        feats = []
        for i in range(0, len(crops), batch):
            t = torch.stack(crops[i:i + batch]).to(device)
            f = model.encode_image(t)
            feats.append(f / f.norm(dim=-1, keepdim=True))
        feats = torch.cat(feats)
        cols.update(_pool(feats, *roof_b, "g_"))      # gate
        cols.update(_pool(feats, *cond_b, "p_"))      # condition

    df = pd.DataFrame(meta)
    for k, v in cols.items():
        df[k] = v
    df["image"] = Path(path).name
    return df


def load_clip(device="cpu"):
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL, pretrained=PRETRAINED)
    model.eval().to(device)
    tokenizer = open_clip.get_tokenizer(MODEL)
    return (model, preprocess,
            _bank(model, tokenizer, ROOF_PROMPTS, device),
            _bank(model, tokenizer, CONDITION_PROMPTS, device))


# ------------------------------------------------------------------ verdict
ROOF_GATE = 0.85        # pooled probability that the tile is roof
CLIP_MOSS_T = 0.45      # p(moss) among the three roof-condition prompts
D_EXG_T = 0.02          # green EXCESS over this roof's own substrate
VEG_EXG = 0.12          # above this the tile is a plant, not a mossy roof
SKY_T = 0.25            # drop a tile that is a quarter sky or more
MIN_ROOF_TILES = 6      # fewer than this and the per-image baseline is noise


def verdict(df):
    """Label each tile, keeping the gate and the disagreement both visible.

    Absolute excess green does not work here, and the measured reason is worth
    recording: over this corpus, tiles of foliage average ExG 0.061 while
    genuinely mossy roof tiles average 0.087. The distributions overlap almost
    completely, so any fixed threshold either marks every tree or misses the
    moss. Worse, the substrate changes the sign -- moss on the brown shingle
    roof in these photographs reads NEGATIVE on absolute ExG, because the
    brown around it is redder than the moss is green.

    What separates them is contrast against the rest of the same roof. Moss is
    greener than its own substrate; a conifer is uniformly green and has no
    substrate at all. So the photometric channel is the tile's ExG minus the
    median ExG of the roof tiles in that image, and anything saturated green
    enough to be a plant is thrown out regardless of what CLIP said.
    """
    d = df.copy()
    on_roof = (d.g_roof >= ROOF_GATE) & (d.sky_frac < SKY_T) & (d.exg < VEG_EXG)

    # the substrate baseline, per image, from the gate-passing tiles only
    base = (d[on_roof].groupby("image").exg.median()
            if on_roof.any() else pd.Series(dtype=float))
    d["exg_base"] = d.image.map(base)
    enough = d.image.map(d[on_roof].groupby("image").size()).fillna(0) >= MIN_ROOF_TILES
    on_roof &= enough & d.exg_base.notna()
    d["d_exg"] = d.exg - d.exg_base

    clip_says = d.p_moss >= CLIP_MOSS_T
    green_says = d.d_exg >= D_EXG_T

    d["on_roof"] = on_roof
    d["label"] = "not roof"
    d.loc[on_roof, "label"] = "clean roof"
    d.loc[on_roof & clip_says & green_says, "label"] = "moss"
    d.loc[on_roof & clip_says & ~green_says, "label"] = "disputed (CLIP only)"
    d.loc[on_roof & ~clip_says & green_says, "label"] = "disputed (green only)"
    d.loc[on_roof & ~clip_says & ~green_says & (d.p_damp >= 0.45), "label"] = "damp"
    # a ranking score, not a probability -- do not report it as one
    d["score"] = np.where(on_roof,
                          d.p_moss * (0.5 + 0.5 * np.clip(d.d_exg / 0.06, 0, 1)), 0.0)
    return d


def overlay(path, df, out_png, tile=TILE):
    """Write the photograph with the called tiles drawn on it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    colours = {"moss": "#2f9e44", "damp": "#1c7ed6",
               "clean roof": "#adb5bd",
               "disputed (CLIP only)": "#f59f00",
               "disputed (green only)": "#ae3ec9"}

    fig, ax = plt.subplots(figsize=(img.size[0] / 200, img.size[1] / 200), dpi=200)
    ax.imshow(img)
    for _, r in df.iterrows():
        if r.label not in colours:
            continue
        if r.label == "clean roof" and r.score < 0:
            continue
        ax.add_patch(Rectangle((r.x, r.y), tile, tile, fill=True,
                               facecolor=colours[r.label],
                               alpha=0.16 + 0.34 * min(r.score, 1.0),
                               edgecolor=colours[r.label], linewidth=0.6))
    n = df.label.value_counts()
    ax.set_title(f"{Path(path).name}\n"
                 + " · ".join(f"{k} {v}" for k, v in n.items() if k != "not roof"),
                 fontsize=5)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default=str(ROOT / "engine" / "results" / "vision"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overlays", type=int, default=6,
                    help="how many of the top images to draw")
    a = ap.parse_args()

    src = Path(a.images)
    paths = sorted(p for p in src.iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if a.limit:
        paths = paths[:a.limit]
    if not paths:
        print(f"no images in {src}", file=sys.stderr)
        return 2

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"loading {MODEL} / {PRETRAINED} on CPU ...")
    clip = load_clip()

    frames = []
    for i, p in enumerate(paths, 1):
        df = score_image(p, clip)
        if len(df):
            frames.append(verdict(df))
        if i % 5 == 0 or i == len(paths):
            print(f"  {i}/{len(paths)} images")

    tiles_df = pd.concat(frames, ignore_index=True)
    tiles_df.to_csv(out / "vision_tiles.csv", index=False)

    roof = tiles_df[tiles_df.on_roof]
    per_img = (roof.assign(is_moss=roof.label == "moss")
               .groupby("image")
               .agg(roof_tiles=("label", "size"),
                    moss_tiles=("is_moss", "sum"),
                    moss_frac=("is_moss", "mean"),
                    mean_p_moss=("p_moss", "mean"),
                    mean_exg=("exg", "mean"),
                    top_score=("score", "max"))
               .sort_values(["moss_frac", "roof_tiles"], ascending=False))
    per_img = per_img[per_img.roof_tiles >= 4]     # too few tiles to mean anything
    per_img.to_csv(out / "vision_by_image.csv")

    print(f"\n  {len(tiles_df):,} tiles over {len(per_img)} images")
    print("  " + tiles_df.label.value_counts().to_string().replace("\n", "\n  "))

    print(f"  roof gate kept {len(roof):,} of {len(tiles_df):,} tiles "
          f"({len(roof)/max(len(tiles_df),1):.0%})")

    # agreement between the two channels, on ROOF tiles only -- measuring it
    # over the whole frame just measures how much garden is in shot
    u = roof
    if len(u) > 2:
        r = float(np.corrcoef(u.p_moss, u.d_exg)[0, 1])
        both = ((u.p_moss >= CLIP_MOSS_T) & (u.d_exg >= D_EXG_T)).sum()
        either = ((u.p_moss >= CLIP_MOSS_T) | (u.d_exg >= D_EXG_T)).sum()
        print(f"\n  CLIP vs roof-relative green: r = {r:+.3f}, "
              f"Jaccard agreement {both}/{either} = {both/max(either,1):.0%}")

    print("\n  MOSSIEST IMAGES")
    for name, r in per_img.head(8).iterrows():
        print(f"    {name:42s} {r.moss_tiles:4.0f}/{r.roof_tiles:4.0f} roof tiles "
              f"({r.moss_frac:5.1%})  mean p(moss) {r.mean_p_moss:.2f}")

    for name in per_img.head(a.overlays).index:
        p = next(q for q in paths if q.name == name)
        overlay(p, tiles_df[tiles_df.image == name], out / f"overlay_{name}.png")
    print(f"\n  -> {out / 'vision_tiles.csv'}")
    print(f"  -> {out / 'vision_by_image.csv'}")
    print(f"  -> {a.overlays} overlays in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
