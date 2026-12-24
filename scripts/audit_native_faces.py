"""Verify small main-camera faces against the 640x480 source, without generator masks.

Run after audit_red_green.py on the B601 letterbox dataset. The independent
native decoder must reproduce every inspected 224px raw frame, including the
three neighbors on either side, before any color verdict is accepted.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd

if __package__:
    from .audit_red_green import SRC, DST, SUITE, CENTERS, as_hsv, hue, check
else:
    from audit_red_green import SRC, DST, SUITE, CENTERS, as_hsv, hue, check


NATIVE = Path("data/rebot_b601_rs_single_arm_block_stacking")
MAIN = "observation/main/rgb"
WRIST = "observation/wrist/rgb"

# Manually reviewed in the original recordings. Coordinates are 224px
# frame landmarks with padding, interpolated only for the position of a
# search box. A hidden face is never inferred from movement of the gripper.
# Keep the two dark-blue objects in EP46 separate.
TRACKS = {
    1: [(298, 132, 148)],
    3: [(183, 108, 146), (201, 110, 145), (216, 108, 108), (228, 109, 94),
        (305, 114, 95), (421, 114, 104)],
    5: [(138, 127, 152)],
    9: [(148, 174, 86), (167, 160, 81)],
    17: [(145, 105, 101), (171, 108, 103)],
    18: [(176, 163, 123), (182, 159, 120), (183, 166, 125)],
    19: [(180, 164, 98), (194, 164, 98), (205, 144, 80), (208, 128, 73),
         (211, 119, 72), (213, 114, 74),
         (215, 110, 77), (225, 105, 92), (229, 103, 88), (370, 115, 90)],
    26: [(125, 160, 104), (143, 160, 104), (152, 143, 97), (157, 134, 100), (159, 129, 102)],
    28: [(284, 105, 98), (289, 101, 112)],
    30: [(232, 190, 89), (270, 184, 83), (530, 205, 80)],
    31: [(246, 187, 93), (329, 177, 91)],
    33: [(261, 197, 107), (374, 191, 111)],
    34: [(182, 190, 100), (199, 191, 101), (204, 190, 106), (209, 183, 112),
         (210, 179, 113), (211, 179, 113), (212, 177, 114),
         (213, 176, 113), (214, 173, 105), (215, 170, 105), (284, 96, 175), (544, 81, 179)],
    35: [(200, 184, 90), (225, 182, 90), (227, 180, 83)],
    36: [(338, 187, 92), (349, 188, 93)],
    37: [(173, 187, 103)],
    42: [(177, 123, 98), (209, 115, 82)],
    46: [(455, 99, 125)],
    49: [(148, 150, 94), (163, 148, 94)],
    50: [(143, 156, 90), (161, 155, 90), (167, 145, 82), (169, 138, 79)],
    51: [(192, 124, 91)],
    52: [(134, 157, 92)],
    53: [(161, 92, 116), (167, 92, 115), (176, 92, 111), (183, 94, 99)],
    56: [(190, 120, 98), (202, 120, 97), (207, 120, 93)],
    57: [(126, 158, 89), (147, 153, 86)],
}
# A face cannot be distinguished from the clamp, an overexposed edge,
# or a background reflection in these original frames.
UNCERTAIN = {
    3: [(183, 421)], 17: [(146, 167)], 18: [(176, 177), (186, 186)],
    19: [(180, 207), (373, 375)], 26: [(125, 151)],
    35: [(200, 225)], 49: [(148, 157)],
    50: [(143, 163)], 53: [(161, 161), (163, 163), (168, 175)], 57: [(128, 145)],
}
# The base in EP46 is light blue, so red is incorrect on the base even
# though both blocks appear dark blue in shadow. Outcomes use 3x3 cores.
PROBES = [
    (17, 145, 105, 101), (17, 170, 108, 103), (18, 182, 159, 120),
    (19, 211, 119, 72), (19, 227, 104, 91), (26, 153, 140, 98), (26, 157, 134, 100),
    (34, 210, 179, 113), (34, 211, 179, 113),
    (36, 343, 187, 93), (46, 458, 99, 126), (49, 158, 148, 93),
    (50, 167, 145, 81), (53, 182, 94, 100), (56, 121, 120, 95), (57, 147, 152, 86),
]
# Wrist edge probes in padded coordinates. Retain weak antialiasing
# measurements even when they do not constitute a connected open face.
EDGES = [(45, 66, 136, 155, 20, 9), (45, 115, 79, 166, 30, 8),
         (53, 26, 7, 165, 14, 11), (54, 132, 119, 164, 5, 3)]


def anchor(e, t):
    frames, xx, yy = np.array(TRACKS[e]).T
    return round(np.interp(t, frames, xx)), round(np.interp(t, frames, yy))


def native_mask(raw, color, e):
    h, s, v = cv2.split(as_hsv(raw))
    c = v - raw.min(axis=2)
    if color == "yellow":
        return (h >= 20) & (h <= 34) & (c >= 15) & (v >= 145)
    if color == "green":
        return (h >= 71) & (h <= 94) & (s >= 50) & (c >= 25) & (v >= 62)
    if color == "red":
        return hue(h, color) & (c >= 36) & (v >= 58)
    if color == "light_blue" and e != 34:
        return (h >= 90) & (h <= 103) & (s >= 65) & (c >= 55) & (v >= 75)
    return (h >= 94) & (h < 118) & (c >= 31) & (s >= 72) & (v >= 43)


def score_small(raw, views, e, t, color, x, y):
    # Place the same search box in both native and model-space views.
    # A single isolated source pixel cannot serve as a projected core.
    mask = native_mask(raw, color, e)
    if e == 3:
        zone = np.s_[149:420, 251:351]
    else:
        zone = np.s_[round((y-28-4)/.35):round((y-28+5)/.35), round((x-4)/.35):round((x+5)/.35)]
    native = np.zeros_like(mask, dtype=np.uint8)
    native[zone] = mask[zone]
    sampled = cv2.resize(native.astype(np.float32), (224, 168), interpolation=cv2.INTER_AREA) >= .35
    n = int(sampled.sum())
    hits = []
    for item in views:
        if item is None:
            hits.append(None)
            continue
        h, s, _ = cv2.split(as_hsv(item[28:196]))
        hits.append(int((sampled & hue(h, "red") & (s >= 30)).sum()))
    if e == 46:
        status = "both_blue_blocks"
    elif any(a <= t <= b for a, b in UNCERTAIN.get(e, [])):
        status = "occluded_or_uncertain"
    elif color == "red":
        status = "original_red"
    elif n < 2:
        status = "insufficient_chroma"
    elif hits[-1]*2 >= n:
        status = "red_supported"
    else:
        status = "inspect_crop"
    return dict(episode=e, frame=t, x=x, y=y, native_pixels=int(native.sum()),
                projected_pixels=n, v3_red=hits[0], v4_red=hits[-1], status=status)


def crop_card(raw, images, e, t, x, y, size=74):
    x0 = np.clip(round(x/.35)-size//2, 0, 640-size)
    y0 = np.clip(round((y-28)/.35)-size//2, 0, 480-size)
    tiles = [raw]
    for image in images:
        if image is not None:
            tiles.append(cv2.resize(image[28:196], (640, 480), interpolation=cv2.INTER_NEAREST_EXACT))
    row = np.hstack([im[y0:y0+size, x0:x0+size] for im in tiles])
    row = cv2.copyMakeBorder(row, 16, 0, 0, 2, cv2.BORDER_CONSTANT)
    cv2.putText(row, f"EP{e:02d} / {t}   ({x},{y})", (3, 12), 0, .37, (255, 255, 255))
    return row


def sheet(path, cards, cols):
    if not cards:
        return
    while len(cards) % cols:
        cards.append(np.zeros_like(cards[0]))
    panel = np.vstack([np.hstack(cards[i:i+cols]) for i in range(0, len(cards), cols)])
    cv2.imwrite(str(path), panel[:, :, ::-1])


# Only these physical objects were marked for review prior to repair.
# Coordinates give movement envelopes on the 224px image, not masks.
# In particular the front camera must not be changed on the high window
# strip, or at the clamp badge that produced the previous false positive.
ALLOW = {
    "main": {
        5: (180, 342, 106, 96, 123, 115), 17: (134, 180, 98, 94, 116, 111),
        18: (173, 194, 140, 110, 185, 144), 19: (205, 232, 94, 67, 137, 99),
        26: (147, 163, 117, 90, 150, 109), 28: (280, 295, 93, 90, 115, 121),
        33: (256, 275, 188, 100, 205, 116), 34: (170, 221, 162, 91, 199, 121),
        35: (194, 234, 168, 73, 198, 99), 36: (330, 363, 177, 87, 197, 104),
        37: (164, 188, 178, 97, 197, 112), 46: (267, 580, 90, 117, 110, 140),
        49: (150, 171, 141, 86, 159, 103), 50: (138, 174, 119, 74, 167, 100),
        53: (156, 193, 85, 91, 102, 121), 56: (55, 216, 110, 82, 131, 112),
        57: (118, 154, 140, 77, 167, 97),
    },
    "wrist": {
        45: (40, 158, 69, 119, 166, 196), 53: (22, 37, 5, 133, 85, 177),
        54: (22, 151, 62, 119, 198, 196),
    },
}


def check_edits(rec, issues):
    if not rec.get("prior_compared"):
        return
    e = rec["episode"]
    for cam, bounds in ALLOW.items():
        for t, x, y, u, v, *_ in rec.get(cam+"_edits", []):
            lo, hi, left, top, right, bottom = bounds.get(e, (0, -1, 0, 0, 0, 0))
            if not (lo <= t <= hi and left <= x and top <= y and u <= right and v <= bottom):
                issues.append(["unexpected_edit", cam, e, t, x, y, u, v])


def review_extra_edits(e, a, b, issues, approved):
    # On original frames the leading edge of the yellow / green face was
    # already visible just outside the search windows. Do not expand ALLOW.
    # Require both full frames, and retain every original box in the report.
    known = {
        19: (range(204, 207), "328c700fe43cbd58c548fbc5dda418002832ebf12cff00ae573bb500c92bc82a"),
        53: (range(158, 165), "27f9c1b4d1b27eb8879027e160c347dcf3fcbfb840855c11843e90adcff6e7a1"),
    }
    if e not in known:
        return
    times, expected = known[e]
    findings = [z for z in issues if z[:3] == ["unexpected_edit", "main", e]]
    if [z[3] for z in findings] != list(times):
        return
    digest = sha256()
    for t in times:
        for f in (a, b):
            digest.update(f[MAIN][t])
    if digest.hexdigest() == expected:
        approved.append(dict(episode=e, sha256=expected, alerts=findings))
        for finding in findings:
            issues.remove(finding)


def original_frames(root, meta, prefix, fps, e, selected):
    record = meta.loc[e]
    start = round(fps*record[prefix+"/from_timestamp"])
    path = root / prefix / ("chunk-%03d/file-%03d.mp4" %
                            (record[prefix+"/chunk_index"], record[prefix+"/file_index"]))
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        last = -2
        for t in sorted(selected):
            if last+1 != t:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start+t)
            success, image = cap.read()
            check(success and image.shape == (480, 640, 3), path, f"EP{e}/{t}")
            yield t, image[:, :, ::-1].copy()
            last = t
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root", type=Path, default=NATIVE)
    parser.add_argument("--input-root", type=Path, default=SRC)
    parser.add_argument("--prior-root", type=Path)
    parser.add_argument("--output-root", type=Path, default=DST)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args()
    root = args.native_root
    dest = args.report_dir or args.output_root / "review/quality"
    cv2.setNumThreads(1)
    fps = json.loads((root/"meta/info.json").read_text())["fps"]
    meta = pd.concat([pd.read_parquet(p) for p in sorted((root/"meta/episodes").glob("*/*.parquet"))])
    meta = meta.set_index("episode_index")
    k = "videos/observation.images.main"
    rows, cards, details, points, issues, wrist, wrist_cards = [], [], [], [], [], [], []
    reviewed, review_cards = [], []
    verified = 0
    for e in range(60):
        rec = json.loads((dest/f"ep{e:02d}.json").read_text())
        check_edits(rec, issues)
        gaps = {t for lo, hi in rec["main_carry"]["small_or_occluded"] for t in range(lo, hi+1)}
        probes = {t: (x, y) for j, t, x, y in PROBES if j == e}
        edges = [z for z in EDGES if z[0] == e]
        if not gaps and not probes and not edges:
            continue
        with ExitStack() as stack:
            def opened(directory):
                p = next((directory/SUITE).glob(f"*/*/data/episode_{e:05d}.hdf5"))
                if directory == args.output_root:
                    check(rec["modified_ns"] == p.stat().st_mtime_ns, p, "stale static report")
                return stack.enter_context(h5py.File(p))
            a, b = opened(args.input_root), opened(args.output_root)
            prev = opened(args.prior_root) if args.prior_root else None
            review_extra_edits(e, a, b, issues, reviewed)
            selected = {s for t in gaps | probes.keys() for s in range(t-3, t+4) if 0 <= s < rec["frames"]}
            for t, raw in original_frames(root, meta, k, fps, e, selected):
                small = cv2.resize(raw, (224, 168), interpolation=cv2.INTER_AREA)
                check(np.array_equal(small, a[MAIN][t, 28:196]), e, f"native alignment {t}")
                verified += 1
                images = [prev[MAIN][t] if prev else None, b[MAIN][t]]
                for item in reviewed:
                    for _, _, episode, frame, x, y, right, bottom in item["alerts"]:
                        if (episode, frame) == (e, t):
                            review_cards.append(crop_card(raw, images, e, t, (x+right)//2, (y+bottom)//2, 110))
                if t in gaps:
                    x, y = anchor(e, t)
                    item = score_small(raw, images, e, t, rec["source"], x, y)
                    item["adjacent_red"] = []
                    for j in (t-1, t+1):
                        u, v = anchor(e, j)
                        h, s, _ = cv2.split(as_hsv(b[MAIN][j, v-4:v+5, u-4:u+5]))
                        item["adjacent_red"].append(int((hue(h, "red") & (s >= 30)).sum()))
                    rows.append(item)
                    cards.append(crop_card(raw, images, e, t, x, y))
                if t in probes:
                    x, y = probes[t]
                    color = "green" if e == 46 else "red"
                    scores = []
                    for image in images:
                        if image is None:
                            scores.append(None)
                            continue
                        h, s, _ = cv2.split(as_hsv(image[y-1:y+2, x-1:x+2]))
                        scores.append(int((hue(h, color) & (s >= 30)).sum()))
                    points.append([e, t, x, y, color, *scores])
                    if scores[-1] < 5:
                        issues.append(["main_probe", *points[-1]])
                    details.append(crop_card(raw, images, e, t, x, y, 110))
            if edges:
                for t, raw in original_frames(root, meta, "videos/observation.images.wrist", fps, e,
                                               {z[1] for z in edges}):
                    check(np.array_equal(cv2.resize(raw, (224, 168), interpolation=cv2.INTER_AREA),
                                         a[WRIST][t, 28:196]), e, f"wrist alignment {t}")
                    images = [prev[WRIST][t] if prev else None, b[WRIST][t]]
                    _, _, x, y, w, h = next(z for z in edges if z[1] == t)
                    scores = []
                    for image in images:
                        if image is None:
                            scores.append(None)
                            continue
                        patch = image[y:y+h, x:x+w].astype(int)
                        residual = patch[:, :, 1 if e == 53 else 2] - patch[:, :, 0]
                        scores.append([int((residual > 28).sum()), int(residual.max())])
                    wrist.append([e, t, x, y, w, h, *scores])
                    if scores[-1][0] >= 5 or scores[-1][1] > 48:
                        issues.append(["wrist_edge", *wrist[-1]])
                    wrist_cards.append(crop_card(raw, images, e, t, x+w//2, y+h//2, 140))
    check(len(rows) == 706, dest, "wrong temporal coverage")
    for start in range(0, len(cards), 72):
        sheet(dest/f"small_{start//72+1:02d}.png", cards[start:start+72], 6)
    sheet(dest/"native_probes.png", details, 3)
    sheet(dest/"native_edges.png", wrist_cards, 2)
    sheet(dest/"reviewed_edits.png", review_cards, 2)
    counts = dict(Counter(r["status"] for r in rows))
    report = dict(main_native_verified=verified, frames=len(rows), counts=counts, probes=points,
                  wrist=wrist, reviewed_edits=reviewed, issues=issues, rows=rows)
    (dest/"native_frames.json").write_text(json.dumps(report, indent=2))
    print(verified, counts, points, wrist, issues)
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
