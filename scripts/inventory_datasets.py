#!/usr/bin/env python3
"""
inventory_datasets.py - read-only audit of a folder full of public datasets.

For every top-level sub-folder it works out: annotation format (YOLO txt, COCO json,
Pascal VOC xml, mask images, class-per-folder), number of images, splits, class names
and instance counts, box-size statistics, image sizes, and any licence / source hints.

Usage:
    python inventory_datasets.py "/path/to/Datasets" --out dataset_inventory

Outputs dataset_inventory.json + dataset_inventory.md (paste the .md back to Claude).
Needs Pillow; PyYAML is optional. Never modifies your files.
"""
import argparse
import json
import random
import re
import statistics
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MASK_TOKENS = {"mask", "masks", "gt", "groundtruth", "segmentation", "segmentationclass", "seg",
               "label", "labels", "annotation", "annotations", "annot", "annots"}
NAME_FILES = {"classes.txt", "obj.names", "labels.txt", "names.txt"}
SPLIT_NAMES = {"train", "training", "val", "valid", "validation", "test", "testing"}
MAX_JSON_BYTES = 600 * 1024 * 1024


def norm_key(name):
    """Key used to spot the same dataset exported in several formats/versions."""
    m = re.match(r"^(?P<n>.+?)\.v\d+[^.]*\.[a-z0-9]+$", name, flags=re.I)
    base = m.group("n") if m else name
    base = re.sub(r"[\s_\-]+", " ", base).strip().lower()
    base = re.sub(r"\s*\b(\d+|v\d+|coco|yolov?\d*|voc)\b\s*$", "", base).strip()
    return base


def is_mask_dir(path, root):
    """True if an image sits in a folder (inside the dataset) whose name looks like a mask/label folder."""
    for part in path.relative_to(root).parts[:-1][-2:]:
        if MASK_TOKENS & set(re.split(r"[^a-z0-9]+", part.lower())):
            return True
    return False


def split_of(path, root):
    for part in path.relative_to(root).parts[:-1]:
        if part.lower() in SPLIT_NAMES:
            return {"training": "train", "validation": "val", "valid": "val", "testing": "test"}.get(part.lower(), part.lower())
    return "unsplit"


def parse_yolo_txt(path):
    """Return list of (class_id, n_tokens, w, h) or None if the file is not a YOLO label file."""
    out = []
    try:
        with open(path, "r", encoding="utf-8", errors="strict") as fh:
            for line in fh:
                tok = line.split()
                if not tok:
                    continue
                if len(tok) < 5 or not re.fullmatch(r"\d+", tok[0]):
                    return None
                vals = [float(t) for t in tok[1:]]
                if len(tok) == 5:
                    out.append((int(tok[0]), 5, vals[2], vals[3]))
                elif len(tok) % 2 == 1:  # polygon: cls + (x,y) pairs
                    xs, ys = vals[0::2], vals[1::2]
                    out.append((int(tok[0]), len(tok), max(xs) - min(xs), max(ys) - min(ys)))
                else:
                    return None
    except (UnicodeDecodeError, ValueError, OSError):
        return None
    return out


def read_yaml_like(path):
    try:
        import yaml  # type: ignore
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            return yaml.safe_load(fh) or {}
    except Exception:
        return {}


def names_from_yaml(d):
    names = d.get("names")
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, list):
        return {i: str(n) for i, n in enumerate(names)}
    return {}


def head(path, n=12):
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            return [ln.strip() for ln in fh.readlines()[:n] if ln.strip()]
    except OSError:
        return []


def scan(root, rng, size_samples):
    info = {
        "name": root.name, "family_key": norm_key(root.name),
        "images": 0, "mask_images": 0, "by_split": Counter(), "formats": set(),
        "classes": {}, "instances": Counter(), "yolo_label_files": 0, "yolo_kinds": Counter(),
        "coco_files": [], "voc_xml": 0, "csv_headers": [], "yaml_files": [], "notes": [],
        "readme_hints": [], "licence_hints": [], "class_folders": Counter(),
    }
    img_paths, yolo_wh = [], []
    yaml_names, coco_names_total = {}, Counter()
    for p in root.rglob("*"):
        if not p.is_file() or p.name.startswith("."):
            continue
        ext = p.suffix.lower()
        low = p.name.lower()
        if ext in IMG_EXT:
            if is_mask_dir(p, root):
                info["mask_images"] += 1
            else:
                info["images"] += 1
                info["by_split"][split_of(p, root)] += 1
                img_paths.append(p)
                rel = p.relative_to(root).parts
                if len(rel) >= 2:
                    info["class_folders"][rel[-2]] += 1
        elif ext in (".yaml", ".yml"):
            d = read_yaml_like(p)
            if d:
                info["yaml_files"].append(str(p.relative_to(root)))
                n = names_from_yaml(d)
                if n and not yaml_names:
                    yaml_names = n
                rb = d.get("roboflow")
                if isinstance(rb, dict):
                    info["licence_hints"].append(
                        f"Roboflow: project={rb.get('project')} v{rb.get('version')} licence={rb.get('license')} url={rb.get('url')}")
        elif ext == ".json":
            if p.stat().st_size > MAX_JSON_BYTES:
                info["notes"].append(f"skipped huge json {p.name}")
                continue
            try:
                with open(p, "r", encoding="utf-8") as fh:
                    d = json.load(fh)
            except Exception:
                continue
            if isinstance(d, dict) and "shapes" in d and "imagePath" in d:
                info["formats"].add("LABELME")
                info["instances"].update(str(sh.get("label")) for sh in d["shapes"])
                continue
            if isinstance(d, dict) and "images" in d and "annotations" in d and "categories" in d:
                cats = {c["id"]: c.get("name", str(c["id"])) for c in d["categories"]}
                cnt = Counter(cats.get(a.get("category_id"), str(a.get("category_id"))) for a in d["annotations"])
                has_seg = sum(1 for a in d["annotations"][:500] if a.get("segmentation"))
                info["formats"].add("COCO")
                info["coco_files"].append({
                    "file": str(p.relative_to(root)), "images": len(d["images"]),
                    "annotations": len(d["annotations"]), "categories": list(cats.values()),
                    "segmentation_present": bool(has_seg)})
                coco_names_total.update(cnt)
        elif ext == ".xml":
            try:
                r = ET.parse(p).getroot()
            except ET.ParseError:
                continue
            if r.tag == "annotation":
                objs = [o.findtext("name", "?") for o in r.findall("object")]
                if objs or r.find("size") is not None:
                    info["formats"].add("VOC")
                    info["voc_xml"] += 1
                    info["instances"].update(objs)
        elif ext == ".csv":
            h = head(p, 1)
            if h:
                info["csv_headers"].append(f"{p.name}: {h[0][:160]}")
        elif ext == ".txt":
            if low in NAME_FILES:
                lines = head(p, 200)
                if lines and not yaml_names:
                    yaml_names = {i: n for i, n in enumerate(lines)}
            elif "readme" in low or "licen" in low:
                info["readme_hints"].extend(head(p, 8))
            else:
                parsed = parse_yolo_txt(p)
                if parsed is not None:
                    info["formats"].add("YOLO")
                    info["yolo_label_files"] += 1
                    for cid, ntok, w, h in parsed:
                        info["instances"][cid] += 1
                        info["yolo_kinds"]["box" if ntok == 5 else "polygon"] += 1
                        if len(yolo_wh) < 20000:
                            yolo_wh.append((w, h))
        elif low in ("license", "license.md", "licence", "readme.md"):
            info["readme_hints"].extend(head(p, 8))

    # class names / counts
    if "YOLO" in info["formats"]:
        names = yaml_names
        info["instances"] = Counter({names.get(k, str(k)) if isinstance(k, int) else k: v for k, v in info["instances"].items()})
        info["classes"] = names
    if "COCO" in info["formats"]:
        info["instances"].update(coco_names_total)
    if info["mask_images"] and not info["formats"]:
        info["formats"].add("MASKS")
        for mp in [q for q in root.rglob("*") if q.suffix.lower() in IMG_EXT and is_mask_dir(q, root)][:5]:
            try:
                import numpy as np
                arr = np.array(Image.open(mp))
                vals = np.unique(arr.reshape(-1, arr.shape[-1]) if arr.ndim == 3 else arr, axis=0 if arr.ndim == 3 else None)
                info["notes"].append(f"mask sample {mp.name}: {len(vals)} unique values, e.g. {vals[:6].tolist()}")
            except Exception:
                pass
    if not info["formats"] and info["images"]:
        folders = [(k, v) for k, v in info["class_folders"].most_common(40) if k.lower() not in SPLIT_NAMES]
        if len(folders) >= 2:
            info["formats"].add("CLASS_FOLDERS")
            info["instances"] = Counter(dict(folders))
            info["notes"].append("no annotation files found: looks like image-level classification folders (no boxes)")
    if not info["formats"]:
        info["formats"].add("UNKNOWN")

    # image sizes
    sample = rng.sample(img_paths, min(size_samples, len(img_paths))) if img_paths else []
    dims = []
    for ip in sample:
        try:
            with Image.open(ip) as im:
                dims.append(im.size)
        except Exception:
            pass
    if dims:
        ws, hs = [d[0] for d in dims], [d[1] for d in dims]
        info["image_size"] = {"median_wh": [int(statistics.median(ws)), int(statistics.median(hs))],
                              "min_wh": [min(ws), min(hs)], "max_wh": [max(ws), max(hs)], "sampled": len(dims)}
    if yolo_wh:
        areas = sorted(w * h for w, h in yolo_wh)
        info["box_area_fraction"] = {"median": round(areas[len(areas) // 2], 4),
                                     "p10": round(areas[int(len(areas) * .1)], 4),
                                     "p90": round(areas[int(len(areas) * .9)], 4)}
        info["boxes_per_labelled_file"] = round(len(yolo_wh) / max(1, info["yolo_label_files"]), 2)
    if "COCO" in info["formats"]:
        ni = sum(c["images"] for c in info["coco_files"])
        na = sum(c["annotations"] for c in info["coco_files"])
        info["annotations_per_image"] = round(na / max(1, ni), 2)
    info["formats"] = sorted(info["formats"])
    info["by_split"] = dict(info["by_split"])
    info["instances"] = dict(info["instances"].most_common(40))
    info["yolo_kinds"] = dict(info["yolo_kinds"])
    info.pop("class_folders")
    info["classes"] = {str(k): v for k, v in info["classes"].items()}
    info["readme_hints"] = info["readme_hints"][:10]
    return info


def to_markdown(results, families):
    out = ["# Dataset inventory", ""]
    out.append("| dataset | format | images | splits | classes -> instances | median img WxH | box area (median) |")
    out.append("|---|---|---|---|---|---|---|")
    for r in results:
        cls = ", ".join(f"{k}: {v}" for k, v in list(r["instances"].items())[:12]) or "-"
        size = "x".join(map(str, r.get("image_size", {}).get("median_wh", ["?", "?"])))
        area = r.get("box_area_fraction", {}).get("median", "-")
        out.append(f"| {r['name']} | {'+'.join(r['formats'])} | {r['images']} | {r['by_split']} | {cls} | {size} | {area} |")
    out.append("")
    dup = {k: v for k, v in families.items() if len(v) > 1}
    if dup:
        out.append("## Possible duplicates (same dataset in several formats/versions)")
        for k, v in dup.items():
            out.append(f"- `{k}`: " + ", ".join(v))
        out.append("")
    out.append("## Details")
    for r in results:
        out.append(f"### {r['name']}")
        for key in ("licence_hints", "readme_hints", "csv_headers", "notes"):
            for line in r[key][:6]:
                out.append(f"- {key}: {line}")
        for c in r["coco_files"]:
            out.append(f"- COCO `{c['file']}`: {c['images']} images, {c['annotations']} annotations, categories={c['categories']}, polygons={c['segmentation_present']}")
        if r["yolo_kinds"]:
            out.append(f"- YOLO label lines: {r['yolo_kinds']}, label files: {r['yolo_label_files']}, boxes/file: {r.get('boxes_per_labelled_file')}")
        if r.get("image_size"):
            out.append(f"- image size (sampled {r['image_size']['sampled']}): {r['image_size']}")
        if r["mask_images"]:
            out.append(f"- mask-like images: {r['mask_images']}")
        out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="folder that contains one sub-folder per dataset")
    ap.add_argument("--out", default="dataset_inventory", help="output file prefix")
    ap.add_argument("--size-samples", type=int, default=300, help="images sampled per dataset for size stats")
    args = ap.parse_args()
    rng = random.Random(0)
    results, families = [], defaultdict(list)
    for d in sorted(p for p in args.root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        print(f"scanning {d.name} ...", flush=True)
        r = scan(d, rng, args.size_samples)
        results.append(r)
        families[r["family_key"]].append(r["name"])
    Path(args.out + ".json").write_text(json.dumps(results, indent=2, default=list), encoding="utf-8")
    md = to_markdown(results, families)
    Path(args.out + ".md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"\nWrote {args.out}.json and {args.out}.md")


if __name__ == "__main__":
    main()
