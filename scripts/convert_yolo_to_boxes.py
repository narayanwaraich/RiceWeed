#!/usr/bin/env python3
"""
convert_yolo_to_boxes.py - turn a Roboflow YOLO export that mixes polygons and boxes into a clean
single-class DETECTION dataset (every label line = 'class cx cy w h').

Why: Ultralytics treats a label file that contains any polygon line as a segmentation file, so its
5-number box lines in the same file are misread. weed-in-paddy-field.v10 mixes 8,639 polygon lines with
4,887 box lines, so it must be converted line by line before it is used for weed-only pre-training.

Usage
    python convert_yolo_to_boxes.py 'Datasets/weed-in-paddy-field.v10i.yolov8' prepared/weed_pretrain_v10 \\
        --class-name weed --splits train,valid
    options: --min-side 0.01  (drop boxes thinner than 1% of the image)
             --link           (symlink images instead of copying)
             --dedupe 4       (drop near-duplicate images, Hamming distance <= 4; needs: pip install imagehash)

Output: <dst>/images/{train,val}, <dst>/labels/{train,val}, <dst>/data.yaml, <dst>/provenance.csv
Read-only on the source. Class ids of every source class are mapped to a single class 0.
"""
import argparse
import csv
import os
import shutil
from collections import Counter
from pathlib import Path

SPLIT_DIRS = {"train": "train", "valid": "val", "val": "val", "validation": "val", "test": "test"}
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".PNG")


def line_to_box(tokens, min_side):
    """Return (cx, cy, w, h, kind) normalised, or None. kind is 'box' or 'polygon'."""
    try:
        v = [float(t) for t in tokens[1:]]
    except ValueError:
        return None
    if len(tokens) == 5:
        cx, cy, w, h = v
        kind = "box"
    elif len(tokens) >= 7 and len(tokens) % 2 == 1:
        xs, ys = v[0::2], v[1::2]
        x1, x2, y1, y2 = max(0.0, min(xs)), min(1.0, max(xs)), max(0.0, min(ys)), min(1.0, max(ys))
        cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        kind = "polygon"
    else:
        return None
    x1, x2, y1, y2 = max(0.0, cx - w / 2), min(1.0, cx + w / 2), max(0.0, cy - h / 2), min(1.0, cy + h / 2)
    w, h = x2 - x1, y2 - y1
    if w < min_side or h < min_side:
        return None
    return (x1 + w / 2, y1 + h / 2, w, h, kind)


def find_image(label, split_root):
    for ext in IMG_EXT:
        p = split_root / "images" / (label.name[: -len(label.suffix)] + ext)
        if p.exists():
            return p
    return None


def main():
    global min_side
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--class-name", default="weed")
    ap.add_argument("--splits", default="train,valid", help="comma list of source split folders to convert")
    ap.add_argument("--min-side", type=float, default=0.01)
    ap.add_argument("--link", action="store_true")
    ap.add_argument("--dedupe", type=int, default=0, help="Hamming distance for near-duplicate removal (0 = off)")
    a = ap.parse_args()
    min_side = a.min_side

    hasher = None
    if a.dedupe:
        try:
            import imagehash
            from PIL import Image
            hasher = (imagehash, Image)
        except ImportError:
            raise SystemExit("--dedupe needs: pip install imagehash pillow")

    stats, prov, seen = Counter(), [], []
    for sp in [s.strip() for s in a.splits.split(",") if s.strip()]:
        root = a.src / sp
        if not (root / "labels").is_dir():
            print(f"skip {sp}: no labels folder"); continue
        out_split = SPLIT_DIRS.get(sp, sp)
        for lab in sorted((root / "labels").glob("*.txt")):
            img = find_image(lab, root)
            if img is None:
                stats["label_without_image"] += 1; continue
            boxes = []
            for line in lab.read_text().splitlines():
                tok = line.split()
                if len(tok) < 5:
                    continue
                b = line_to_box(tok, min_side)
                if b is None:
                    stats["dropped_lines"] += 1; continue
                stats[f"kept_{b[4]}"] += 1
                boxes.append(b)
            if not boxes:
                stats["images_without_boxes"] += 1; continue
            if hasher:
                ih, PIL_Image = hasher
                with PIL_Image.open(img) as im:
                    hh = ih.phash(im)
                if any(hh - s <= a.dedupe for s in seen):
                    stats["near_duplicate_images"] += 1; continue
                seen.append(hh)
            name = img.name
            (a.dst / "images" / out_split).mkdir(parents=True, exist_ok=True)
            (a.dst / "labels" / out_split).mkdir(parents=True, exist_ok=True)
            dst_img = a.dst / "images" / out_split / name
            if not dst_img.exists():
                if a.link:
                    os.symlink(img.resolve(), dst_img)
                else:
                    shutil.copy2(img, dst_img)
            (a.dst / "labels" / out_split / (Path(name).stem + ".txt")).write_text(
                "".join(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for cx, cy, w, h, _ in boxes))
            stats[f"images_{out_split}"] += 1
            prov.append({"file": name, "source_dataset": a.src.name, "source_split": sp, "boxes": len(boxes)})
    (a.dst / "data.yaml").write_text(f"path: {a.dst.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: {a.class_name}\n")
    with open(a.dst / "provenance.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "source_dataset", "source_split", "boxes"])
        w.writeheader(); w.writerows(prov)
    print("converted:", dict(stats))
    print(f"wrote {a.dst}/data.yaml, provenance.csv ({len(prov)} images)")


if __name__ == "__main__":
    main()
