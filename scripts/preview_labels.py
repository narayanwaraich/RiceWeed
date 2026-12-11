#!/usr/bin/env python3
"""
preview_labels.py - draw a dataset's labels on random images so you can SEE what was annotated.

Answers the questions the inventory cannot: which class id is rice and which is weed? Is a box a whole
clump, a single blade or a patch? Is rice present but unlabeled? Is the view close-up or drone?

Usage:
    python preview_labels.py '/path/to/Datasets/paddy-Weed.v1i.yolov8' --out previews/paddy_weed.png
    python preview_labels.py '/path/to/Datasets/rice seedling and weed dataset' --out previews/ma.png --n 8
    options: --n 12 --cols 4 --split train --seed 0 --tile 520 --format auto|yolo|coco|csv|mask

Formats (auto-detected): YOLO txt (boxes and/or polygons; names from data.yaml), COCO json,
Roboflow-style CSV (_annotations.csv), and image + mask-folder pairs (e.g. PixelLabelData).
Upload the PNG to Claude to get a second pair of eyes. Needs Pillow + numpy; PyYAML optional. Read-only.
"""
import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
PALETTE = [(255, 64, 64), (64, 200, 255), (255, 210, 40), (120, 255, 120), (230, 120, 255), (255, 150, 60), (180, 180, 180)]
MASK_TOKENS = {"mask", "masks", "gt", "pixellabeldata", "label", "labels", "annotation", "annotations", "segmentation", "seg"}
SPLITS = {"train": "train", "training": "train", "val": "val", "valid": "val", "validation": "val", "test": "test", "testing": "test"}


def split_of(path, root):
    for part in path.relative_to(root).parts[:-1]:
        if part.lower() in SPLITS:
            return SPLITS[part.lower()]
    return "unsplit"


def yaml_names(root):
    for y in list(root.rglob("data.yaml")) + list(root.rglob("*.yaml")):
        try:
            import yaml
            d = yaml.safe_load(y.read_text(encoding="utf-8", errors="ignore")) or {}
            n = d.get("names")
            if isinstance(n, dict):
                return {int(k): str(v) for k, v in n.items()}
            if isinstance(n, list):
                return {i: str(v) for i, v in enumerate(n)}
        except Exception:
            continue
    return {}


def img_for_label(txt):
    parts = list(txt.parts)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i].lower() == "labels":
            img_path = Path(*parts[:i], "images", *parts[i + 1:])
            for ext in (".jpg", ".jpeg", ".png", ".JPG", ".bmp", ".webp"):
                if img_path.with_suffix(ext).exists():
                    return img_path.with_suffix(ext)
    for ext in (".jpg", ".jpeg", ".png", ".JPG"):
        if txt.with_suffix(ext).exists():
            return txt.with_suffix(ext)
    return None


def load_yolo(root):
    names = yaml_names(root)
    items = []
    for txt in root.rglob("*.txt"):
        if txt.name.lower() in {"classes.txt", "obj.names", "labels.txt", "names.txt"} or "readme" in txt.name.lower():
            continue
        img = img_for_label(txt)
        if img is None:
            continue
        boxes, polys = [], []
        try:
            for line in txt.read_text().splitlines():
                t = line.split()
                if len(t) < 5:
                    continue
                c = int(t[0])
                v = [float(x) for x in t[1:]]
                if len(t) == 5:
                    boxes.append((c, v[0] - v[2] / 2, v[1] - v[3] / 2, v[0] + v[2] / 2, v[1] + v[3] / 2))
                elif len(t) % 2 == 1:
                    pts = list(zip(v[0::2], v[1::2]))
                    polys.append((c, pts))
        except ValueError:
            continue
        items.append({"image": img, "boxes": boxes, "polys": polys, "norm": True, "split": split_of(img, root)})
    return items, names


def load_coco(root):
    items, names = [], {}
    for js in root.rglob("*.json"):
        try:
            d = json.loads(js.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not (isinstance(d, dict) and {"images", "annotations", "categories"} <= d.keys()):
            continue
        for c in d["categories"]:
            names[c["id"]] = str(c.get("name", c["id"]))
        by = defaultdict(list)
        for a in d["annotations"]:
            by[a["image_id"]].append(a)
        for im in d["images"]:
            p = js.parent / im["file_name"]
            if not p.exists():
                continue
            boxes, polys = [], []
            for a in by.get(im["id"], []):
                x, y, w, h = a["bbox"]
                boxes.append((a["category_id"], x, y, x + w, y + h))
                seg = a.get("segmentation")
                if isinstance(seg, list):
                    for s in seg:
                        if isinstance(s, list) and len(s) >= 6:
                            polys.append((a["category_id"], list(zip(s[0::2], s[1::2]))))
            items.append({"image": p, "boxes": boxes, "polys": polys, "norm": False, "dual": True, "split": split_of(p, root)})
    return items, names


def load_csv(root):
    items, per = [], defaultdict(lambda: defaultdict(list))
    for cs in root.rglob("*.csv"):
        try:
            with open(cs, newline="", encoding="utf-8") as fh:
                rd = csv.DictReader(fh)
                if not rd.fieldnames or not {"filename", "xmin", "ymin", "xmax", "ymax"} <= set(rd.fieldnames):
                    continue
                for r in rd:
                    per[cs][r["filename"]].append((r.get("class", "?"), float(r["xmin"]), float(r["ymin"]), float(r["xmax"]), float(r["ymax"])))
        except Exception:
            continue
    for cs, files in per.items():
        for fn, bx in files.items():
            p = cs.parent / fn
            if p.exists():
                items.append({"image": p, "boxes": bx, "polys": [], "norm": False, "split": split_of(p, root)})
    return items, {}


def load_mask(root):
    imgs, masks = [], []
    for p in root.rglob("*"):
        if p.suffix.lower() not in IMG_EXT:
            continue
        toks = set()
        for part in p.relative_to(root).parts[:-1][-2:]:
            toks |= set(re.split(r"[^a-z0-9]+", part.lower()))
        (masks if toks & MASK_TOKENS else imgs).append(p)
    if not imgs or not masks:
        return [], {}
    key = lambda p: re.sub(r"\D", "", p.stem) or p.stem
    mk = {key(m): m for m in masks}
    items = []
    for im in sorted(imgs):
        m = mk.get(key(im))
        if m:
            items.append({"image": im, "mask": m, "boxes": [], "polys": [], "split": split_of(im, root)})
    if not items and len(imgs) == len(masks):
        items = [{"image": a, "mask": b, "boxes": [], "polys": [], "split": "unsplit"} for a, b in zip(sorted(imgs), sorted(masks))]
    return items, {}


def render(item, names, colors, tile):
    im = Image.open(item["image"]).convert("RGB")
    w, h = im.size
    scale = tile / max(w, h)
    im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    W, H = im.size
    if item.get("mask") is not None:
        arr = np.array(Image.open(item["mask"]))
        if arr.ndim == 3:
            arr = arr[..., 0]
        arr = np.array(Image.fromarray(arr.astype(np.uint8)).resize((W, H), Image.NEAREST))
        over = np.zeros((H, W, 3), np.uint8)
        for v in np.unique(arr):
            if v == 0:
                continue
            over[arr == v] = colors(int(v))
        base = np.array(im).astype(float)
        m = (arr > 0)[..., None]
        im = Image.fromarray((np.where(m, 0.55 * base + 0.45 * over, base)).astype(np.uint8))
    d = ImageDraw.Draw(im)
    sx, sy = (W, H) if item.get("norm") else (W / w, H / h)
    for c, x1, y1, x2, y2 in item["boxes"]:
        d.rectangle([x1 * sx, y1 * sy, x2 * sx, y2 * sy], outline=colors(c), width=3)
    for c, pts in item["polys"]:
        d.line([(x * sx, y * sy) for x, y in pts] + [(pts[0][0] * sx, pts[0][1] * sy)], fill=colors(c), width=2)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--out", type=Path, default=Path("preview.png"))
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--split", default="any")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tile", type=int, default=520)
    ap.add_argument("--format", default="auto", choices=["auto", "yolo", "coco", "csv", "mask"])
    a = ap.parse_args()

    loaders = {"coco": load_coco, "csv": load_csv, "yolo": load_yolo, "mask": load_mask}
    order = [a.format] if a.format != "auto" else ["coco", "csv", "yolo", "mask"]
    items, names, used = [], {}, None
    for f in order:
        items, names = loaders[f](a.dataset)
        if items:
            used = f
            break
    if not items:
        raise SystemExit("no labeled images found (try --format)")
    if a.split != "any":
        items = [i for i in items if i["split"] == a.split] or items

    cnt = Counter()
    for it in items:
        for b in it["boxes"]:
            cnt[b[0]] += 1
        if not it.get("dual"):  # COCO polygons repeat their bbox; YOLO polygons are separate objects
            for p in it["polys"]:
                cnt[p[0]] += 1
    seen = sorted(cnt, key=lambda k: str(k))
    cmap = {k: PALETTE[i % len(PALETTE)] for i, k in enumerate(seen)}
    colors = lambda c: cmap.get(c, PALETTE[int(c) % len(PALETTE)] if isinstance(c, int) else PALETTE[-1])
    label = lambda c: f"{c}={names[c]}" if c in names else str(c)

    print(f"format: {used} | labeled images: {len(items)} | splits: {dict(Counter(i['split'] for i in items))}")
    print("instances per class:", {label(k): v for k, v in sorted(cnt.items(), key=lambda kv: str(kv[0]))} or "(mask dataset: see colours)")
    if used == "mask":
        vals = Counter()
        for it in random.Random(0).sample(items, min(20, len(items))):
            vals.update(np.unique(np.array(Image.open(it["mask"]))).tolist())
        print("mask values seen in 20 samples (0 is usually background):", dict(vals))

    rng = random.Random(a.seed)
    pick = rng.sample(items, min(a.n, len(items)))
    tiles = [render(it, names, colors, a.tile) for it in pick]
    cols = min(a.cols, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    head = 36 + 22 * ((len(seen) + 2) // 3 if seen else 1)
    sheet = Image.new("RGB", (cols * a.tile, head + rows * (a.tile + 22)), (24, 24, 24))
    dr = ImageDraw.Draw(sheet)
    dr.text((8, 6), f"{a.dataset.name}  |  format={used}  |  {len(items)} labeled images", fill=(255, 255, 255))
    for i, k in enumerate(seen):
        x, y = 8 + (i % 3) * (a.tile // 2 + 40), 28 + (i // 3) * 22
        dr.rectangle([x, y, x + 14, y + 14], fill=colors(k))
        dr.text((x + 20, y), f"{label(k)}  (n={cnt[k]})", fill=(255, 255, 255))
    for i, (t, it) in enumerate(zip(tiles, pick)):
        x, y = (i % cols) * a.tile, head + (i // cols) * (a.tile + 22)
        sheet.paste(t, (x, y + 20))
        dr.text((x + 4, y + 4), f"{it['image'].name[:48]}  [{it['split']}]", fill=(200, 200, 200))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out)
    print(f"wrote {a.out} ({sheet.size[0]}x{sheet.size[1]})")


if __name__ == "__main__":
    main()
