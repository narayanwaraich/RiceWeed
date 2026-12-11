#!/usr/bin/env python3
"""
prepare_batches.py - turn your original photos into labeling-ready working copies, in rounds.

What it does
  * applies the EXIF rotation once and resizes to --long pixels on the long side (JPEG, EXIF stripped),
    so every labeling tool and the trainer see the same upright pixels;
  * sorts the copies into folders by labeling round, using splits.csv from make_splits.py:
        round0/  ~60 train/val images spread over all plots and bursts: label these by hand first
        round1/  the remaining train/val images: label with model pre-labels after round 0
        test/    the test images: label by hand WITHOUT pre-labels
  * writes manifest.csv (original name, split, plot, spot, fold, round, original and new size).
Originals are never touched.

Usage
    python prepare_batches.py --photos data/raw/own --splits data/interim/splits.csv \\
        --out data/interim/work_2048 --long 2048 --round0 60 --seed 42
    add --dry-run to see the plan without writing images.
"""
import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps


def pick_round0(rows, n0, per_spot, min_per_plot, rng):
    """Spread n0 images over plots (proportional, at least min_per_plot) and over bursts inside each plot."""
    pool = [r for r in rows if r["split"] in ("train", "val")]
    by_plot = defaultdict(list)
    for r in pool:
        by_plot[r["plot"]].append(r)
    total = len(pool)
    quota = {p: min(len(v), max(min_per_plot, round(n0 * len(v) / total))) for p, v in by_plot.items()}
    chosen = set()
    for p, imgs in by_plot.items():
        by_spot = defaultdict(list)
        for r in imgs:
            by_spot[r["spot"]].append(r)
        spots = list(by_spot)
        rng.shuffle(spots)
        for g in by_spot.values():
            rng.shuffle(g)
        taken, depth = 0, 0
        while taken < quota[p] and depth < per_spot:
            for s in spots:
                if taken >= quota[p]:
                    break
                if depth < len(by_spot[s]):
                    chosen.add(by_spot[s][depth]["filename"])
                    taken += 1
            depth += 1
        # if bursts were too small to fill the quota, top up from what is left
        rest = [r["filename"] for r in imgs if r["filename"] not in chosen]
        rng.shuffle(rest)
        for fn in rest[: max(0, quota[p] - sum(1 for r in imgs if r["filename"] in chosen))]:
            chosen.add(fn)
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, required=True, help="folder with the original photos")
    ap.add_argument("--splits", type=Path, required=True, help="splits.csv from make_splits.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--long", type=int, default=2048, help="long side in pixels")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--round0", type=int, default=60, help="images in the first hand-labeled round")
    ap.add_argument("--per-spot", type=int, default=2, help="at most this many round-0 images per burst (unless needed)")
    ap.add_argument("--min-per-plot", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    with open(a.splits, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rng = random.Random(a.seed)
    r0 = pick_round0(rows, a.round0, a.per_spot, a.min_per_plot, rng)
    for r in rows:
        r["round"] = "test" if r["split"] == "test" else ("round0" if r["filename"] in r0 else "round1")

    files = {p.name: p for p in a.photos.rglob("*") if p.is_file()}
    out_rows, missing = [], []
    for r in sorted(rows, key=lambda r: r["filename"]):
        src = files.get(r["filename"])
        if src is None:
            missing.append(r["filename"])
            continue
        dst = a.out / r["round"] / (Path(r["filename"]).stem + ".jpg")
        ow = oh = nw = nh = None
        if not a.dry_run:
            with Image.open(src) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                ow, oh = im.size
                if max(im.size) > a.long:
                    im.thumbnail((a.long, a.long), Image.LANCZOS)
                nw, nh = im.size
                dst.parent.mkdir(parents=True, exist_ok=True)
                im.save(dst, "JPEG", quality=a.quality, optimize=True)
        out_rows.append({"filename": r["filename"], "work_file": f"{r['round']}/{dst.name}", "split": r["split"],
                         "plot": r["plot"], "spot": r["spot"], "fold": r.get("fold", ""), "round": r["round"],
                         "orig_w": ow, "orig_h": oh, "work_w": nw, "work_h": nh})
    if not a.dry_run:
        a.out.mkdir(parents=True, exist_ok=True)
        with open(a.out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)

    cnt = Counter((r["round"], r["plot"]) for r in out_rows)
    plots = sorted({r["plot"] for r in out_rows})
    print(f"{'plot':8} {'round0':>7} {'round1':>7} {'test':>6}")
    for p in plots:
        print(f"{p:8} {cnt[('round0', p)]:>7} {cnt[('round1', p)]:>7} {cnt[('test', p)]:>6}")
    tot = Counter(r["round"] for r in out_rows)
    print(f"{'TOTAL':8} {tot['round0']:>7} {tot['round1']:>7} {tot['test']:>6}")
    if missing:
        print(f"\nWARNING: {len(missing)} photos listed in splits.csv were not found under {a.photos}, e.g. {missing[:5]}")
    print("\n" + ("dry run: nothing written" if a.dry_run else f"wrote {len(out_rows)} images and manifest.csv to {a.out}"))
    print("Label round0 first, train a quick model, pre-label round1, and label test by hand with no pre-labels.")


if __name__ == "__main__":
    main()
