#!/usr/bin/env python3
"""
session_groups.py - read EXIF from your field photos and group them into
capture SESSIONS (field/day/visit) and SPOTS (burst of shots at one place).

Why: photos of the same clump taken seconds apart are near-duplicates. If some land in
train and others in test, your metrics look better than they are. Splitting by spot/session
prevents that. make_splits.py consumes the CSV written here.

Usage:
    python session_groups.py /path/to/original_photos --out sessions.csv
    python session_groups.py /path/to/original_photos --gap-min 20 --spot-sec 60 --spot-m 10

A new SESSION starts when the time gap to the previous photo exceeds --gap-min minutes
(or GPS jumps more than --session-m metres). A new SPOT starts inside a session when the gap
exceeds --spot-sec seconds (or GPS moves more than --spot-m metres). Check the printed
table against your memory/thumbnails and tune the thresholds until sessions match reality.
Needs Pillow only. Never modifies photos.
"""
import argparse
import csv
import math
import re
from datetime import datetime
from pathlib import Path

from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic"}
TAG_ORIENT, TAG_MODEL, TAG_DT = 274, 272, 306
IFD_EXIF, IFD_GPS = 0x8769, 0x8825
TAG_DT_ORIG, TAG_OFFSET_ORIG = 36867, 36881


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def gps_to_deg(vals, ref):
    if not vals or len(vals) != 3:
        return None
    d, m, s = (_num(x) for x in vals)
    if None in (d, m, s):
        return None
    deg = d + m / 60.0 + s / 3600.0
    return -deg if str(ref).upper() in ("S", "W") else deg


def haversine_m(a, b):
    (la1, lo1), (la2, lo2) = a, b
    p1, p2 = math.radians(la1), math.radians(la2)
    dphi, dl = p2 - p1, math.radians(lo2 - lo1)
    h = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(h))


def read_meta(path):
    meta = {"filename": path.name, "datetime": None, "time_source": "", "lat": None, "lon": None,
            "width": None, "height": None, "orientation": None, "model": ""}
    try:
        with Image.open(path) as im:
            meta["width"], meta["height"] = im.size
            ex = im.getexif()
            meta["orientation"] = ex.get(TAG_ORIENT)
            meta["model"] = str(ex.get(TAG_MODEL, "")).strip()
            sub = ex.get_ifd(IFD_EXIF) if hasattr(ex, "get_ifd") else {}
            raw = sub.get(TAG_DT_ORIG) or ex.get(TAG_DT)
            if raw:
                try:
                    meta["datetime"] = datetime.strptime(str(raw).strip(), "%Y:%m:%d %H:%M:%S")
                    meta["time_source"] = "exif"
                except ValueError:
                    pass
            gps = ex.get_ifd(IFD_GPS) if hasattr(ex, "get_ifd") else {}
            if gps:
                meta["lat"] = gps_to_deg(gps.get(2), gps.get(1))
                meta["lon"] = gps_to_deg(gps.get(4), gps.get(3))
    except Exception as e:  # unreadable file
        meta["time_source"] = f"error:{type(e).__name__}"
    if meta["datetime"] is None:
        meta["datetime"] = datetime.fromtimestamp(path.stat().st_mtime)
        if not meta["time_source"].startswith("error"):
            meta["time_source"] = "file_mtime"
    return meta


def number_in_name(name):
    m = re.search(r"(\d+)", name)
    return int(m.group(1)) if m else -1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", type=Path)
    ap.add_argument("--out", type=Path, default=Path("sessions.csv"))
    ap.add_argument("--gap-min", type=float, default=30, help="minutes of silence that start a new session")
    ap.add_argument("--session-m", type=float, default=150, help="GPS jump (m) that starts a new session")
    ap.add_argument("--spot-sec", type=float, default=90, help="seconds of silence that start a new spot")
    ap.add_argument("--spot-m", type=float, default=15, help="GPS move (m) that starts a new spot")
    args = ap.parse_args()

    files = sorted(p for p in args.photos.rglob("*") if p.suffix.lower() in EXTS and not p.name.startswith("."))
    if not files:
        raise SystemExit(f"no images found under {args.photos}")
    rows = [read_meta(p) for p in files]
    rows.sort(key=lambda r: (r["datetime"], number_in_name(r["filename"]), r["filename"]))

    s_idx, p_idx, prev = 0, 0, None
    for r in rows:
        gps = (r["lat"], r["lon"]) if r["lat"] is not None and r["lon"] is not None else None
        if prev is None:
            s_idx, p_idx = 1, 1
        else:
            gap = (r["datetime"] - prev["datetime"]).total_seconds()
            moved = haversine_m(prev["gps"], gps) if gps and prev["gps"] else None
            if gap > args.gap_min * 60 or (moved is not None and moved > args.session_m):
                s_idx += 1
                p_idx = 1
            elif gap > args.spot_sec or (moved is not None and moved > args.spot_m):
                p_idx += 1
        r["session"], r["spot"] = f"S{s_idx:02d}", f"S{s_idx:02d}-P{p_idx:03d}"
        r["gps"] = gps
        prev = r

    fields = ["filename", "datetime", "time_source", "lat", "lon", "width", "height", "orientation", "model", "session", "spot"]
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "datetime": r["datetime"].isoformat(sep=" ")})

    print(f"{len(rows)} images -> {args.out}\n")
    print(f"{'session':8} {'n':>4} {'spots':>5}  {'first photo':20} {'last photo':20} {'files':>11}  gps(lat,lon)")
    for sid in sorted({r["session"] for r in rows}):
        g = [r for r in rows if r["session"] == sid]
        nums = [number_in_name(r["filename"]) for r in g]
        gl = [(r["lat"], r["lon"]) for r in g if r["lat"] is not None]
        cen = f"{sum(a for a, _ in gl) / len(gl):.5f},{sum(b for _, b in gl) / len(gl):.5f}" if gl else "no GPS"
        print(f"{sid:8} {len(g):>4} {len({r['spot'] for r in g}):>5}  {g[0]['datetime']:%Y-%m-%d %H:%M}    "
              f"{g[-1]['datetime']:%Y-%m-%d %H:%M}    {min(nums)}-{max(nums)}  {cen}")
    no_exif = sum(1 for r in rows if r["time_source"] != "exif")
    rot = sum(1 for r in rows if r["orientation"] not in (None, 1))
    land = sum(1 for r in rows if r["width"] and r["height"] and r["width"] > r["height"])
    print(f"\nwithout EXIF time (used file mtime): {no_exif} | EXIF orientation != 1: {rot} | landscape pixel layout: {land}")
    print("If 'no EXIF time' is large, the photos were stripped/converted: tell Claude and use filename ranges instead.")


if __name__ == "__main__":
    main()
