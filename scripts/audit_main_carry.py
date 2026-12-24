"""Independent main-camera check for the B601 red-on-green recordings.

Find visible picked faces in the ORIGINAL image, including failed grasp attempts.
Never infer visibility from an augmented image, a changed-pixel mask, or an
adjacent-frame difference. This module is called by audit_red_green.py.
"""
from hashlib import sha256

import cv2
import numpy as np


def intervals(frames):
    groups = []
    for frame in frames:
        if groups and frame == groups[-1][1]+1:
            groups[-1][1] = frame
        else:
            groups.append([frame, frame])
    return groups


def holds(g):
    # Match every close to its following open. A terminal close in free
    # space, and recordings starting with a closed gripper, are not picks.
    for i in np.flatnonzero(~g[:-1] & g[1:]) + 1:
        ends = np.flatnonzero(~g[i:])
        if len(ends):
            yield int(i), int(i + ends[0])


def components(raw, color):
    """Connected native color patches, with a score for block-like geometry."""
    h, s, v = cv2.split(cv2.cvtColor(raw, cv2.COLOR_RGB2HSV))
    c = v - raw.min(axis=2)
    if color == "red":
        m = ((h >= 166) | (h <= 7)) & (c >= 42) & (v >= 70)
    elif color == "yellow":
        m = ((h >= 22) & (h <= 34) & (c >= 25) & (v >= 139)
             & (raw[..., 0].astype(int)+13 >= raw[..., 1]))
    elif color == "green":
        m = (h >= 74) & (h <= 93) & (c >= 29) & (v >= 64) & (s >= 82)
    elif color == "light_blue":
        m = (h >= 93) & (h <= 100) & (c >= 86) & (v >= 106)
    else:
        m = (h >= 100) & (h <= 112) & (c >= 65) & (v >= 80) & (s >= 108)
    # Green foliage and the cool rails above the desk are outside the
    # motion envelope. The yellow block reaches row 50 on EP19.
    m[:46 if color == "yellow" else 60] = False
    m[:, :37] = False
    m[:, 211:] = False
    _, labels, stats, centers = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    for j, (x, y, w, height, n) in enumerate(stats):
        if not j or n < 4 or w > 20 or height > 20:
            continue
        region = np.s_[y:y+height, x:x+w]
        mask = labels[region] == j
        cx, cy = centers[j]
        sat = float(np.mean(s[region][mask]))
        val = float(np.mean(v[region][mask]))
        hu = float(np.mean(h[region][mask]))
        context = v[max(y-6, 0):y+height+6, max(x-6, 0):x+w+6]
        dark = np.count_nonzero(context <= 64)
        score = min(n/36, 1) + min(dark/50, 1)*.35 + .65*min(n/(w*height), 1)
        if color in ("dark_blue", "light_blue"):
            score += .7*min(val/205, 1) + .6*min(sat/165, 1)
        elif color == "yellow":
            score += .7*min(val/205, 1) + .45*min(sat/105, 1) - max(0, hu-32)*.1
        elif color == "red":
            score += 1
        else:
            score += .6*min(sat/155, 1) + .6*min(val/180, 1)
        yield cx, cy, score, region, mask


def locate(raw, color, prev):
    best = None
    best_score = .66
    for cx, cy, strength, region, mask in components(raw, color):
        distance = min(np.hypot(cx-prev[0], cy-prev[1]), 36)
        score = strength - .027*distance
        if score > best_score:
            best_score = score
            best = (cx, cy, region, mask)
    return best


# The former background strip included the actual lifted blocks in 3
# trajectories. These are hand-checked trajectories of the original
# upper face, keyed by the first frame and per-frame center (padded y).
# Permit only that moving 13x13 ROI. It remains subject to color checks.
HIGH = {
    0: (169, [(137, 74), (136, 72), (134, 70), (131, 70), (131, 70), (129, 72)]),
    19: (236, [(97, 69), (96, 66), (96, 62), (97, 56), (97, 56), (98, 55), (99, 54),
               (101, 54), (102, 57), (103, 58), (103, 60), (103, 63), (103, 69)]),
    25: (179, [(84, 74), (84, 74), (86, 72), (88, 68), (90, 66), (92, 65),
               (92, 65), (96, 64), (99, 63), (101, 64), (104, 64), (104, 65),
               (110, 66), (112, 68), (115, 70), (117, 71), (117, 71)]),
}

# Raw + output bytes of the complete top strip from the first high frame
# to one frame after the last. A few motion-smoothed pixels in the vicinity
# of the raised block extend past its 13x13 crop. Keep those measurements;
# a new change anywhere else or any new pixels must trigger review.
HIGH_REVIEW = {
    0: "34fa6cd3fbd46d223815604f241e4bbd53b257c057c9c211e3042fe28ff2085a",
    19: "d1e47d720006d2c4e0eb525f0a3c747265990192f7c36b9016ad67c44069cfe4",
    25: "faa62f5a67dbdd220bdd896916a2e1417e4b4c8c1051e4b0fdbe5d5c04d1e1be",
}


def review_top(a, b, info):
    ep = info["episode"]
    if ep not in HIGH:
        return
    start, centers = HIGH[ep]
    end = start+len(centers)+1
    x, y = [z["observation/main/rgb"][start:end, 28:67] for z in (a, b)]
    digest = sha256(x.tobytes()+y.tobytes()).hexdigest()
    info["top_review"] = dict(start=start, end_exclusive=end, digest=digest,
                              matched=digest == HIGH_REVIEW[ep], margins=[])


def background(info, raw, painted, times):
    """Check every pixel of the background strips outside moving faces."""
    ep = info["episode"]
    top = np.any(raw[:, :39] != painted[:, :39], axis=3)
    if ep in HIGH:
        start, positions = HIGH[ep]
        review = info["top_review"]
        for i, t in enumerate(times):
            if 0 <= t-start < len(positions):
                x, y = positions[t-start]
                top[i, y-28-6:y-28+7, x-6:x+7] = False
            if start <= t < review["end_exclusive"] and top[i].any():
                for yy, xx in np.argwhere(top[i]):
                    delta = np.abs(raw[i, yy, xx].astype(int)-painted[i, yy, xx]).max()
                    review["margins"].append([t, int(xx), int(yy)+28, int(delta)])
                if review["matched"]:
                    top[i] = False
    return top.sum((1, 2)) + np.any(raw[:, 39:, :35] != painted[:, 39:, :35], axis=3).sum((1, 2))


def check_frame(frame, patch):
    _, _, region, mask = patch
    h, s, _ = cv2.split(cv2.cvtColor(frame[region], cv2.COLOR_RGB2HSV))
    red = ((h <= 7) | (h >= 164)) & (s >= 35)
    return int(red[mask].sum())


def blue_shadow(raw, painted):
    """Find compact blue faces which remain blue, including partially changed pixels."""
    def blue(image):
        r, g, b = np.moveaxis(image.astype(np.int16), 3, 0)
        return ((b >= 67) & (b-r >= 48) & (b-g >= 18) & (g >= r-13)
                & ((b-r)*100 >= 45*b))
    mask = blue(raw) & blue(painted)
    scores = np.zeros(len(raw), dtype=int)
    for j in np.flatnonzero(mask.any((1, 2))):
        _, _, regions, _ = cv2.connectedComponentsWithStats(mask[j].astype(np.uint8))
        scores[j] = max((size for _, _, w, h, size in regions[1:] if min(w, h) >= 2), default=0)
    return scores


def check_shadow(a, b, prior, info, base_center):
    x, y = base_center
    key = "observation/main/rgb"
    cases = []
    if "blue" in info["base"]:
        cases.append((0, len(a[key]), x, y, "receiver"))
    # Exposed blue sides when the gripper partly covers, or has just
    # released, a picked object. Locations were identified on raw frames.
    extra = {1: (301, 308, 133, 162), 5: (138, 142, 127, 152),
             23: (164, 180, 158, 91), 28: (90, 97, 102, 87)}
    if info["episode"] in extra:
        cases.append((*extra[info["episode"]], "picked"))
    for start, end, x, y, kind in cases:
        region = np.s_[start:end, y-6:y+7, x-6:x+7]
        raw = a[key][region]
        score = blue_shadow(raw, b[key][region])
        rec = dict(kind=kind, start=start, frames=end-start, x=x, y=y,
                   peak=int(score.max()), peak_frame=int(start+score.argmax()),
                   flagged=intervals((start+np.flatnonzero(score >= 7)).tolist()))
        if prior is not None:
            old = blue_shadow(raw, prior[key][region])
            rec[info["prior_tag"] + "_peak"] = int(old.max())
            rec[info["prior_tag"] + "_flagged"] = intervals((start+np.flatnonzero(old >= 7)).tolist())
        info.setdefault("main_shadows", []).append(rec)
        if rec["flagged"]:
            info["issues"].append(["main_shadow", kind, rec["peak_frame"], rec["peak"]])


def scan(a, b, prior, info, p0):
    """Return all raw detections, including small or fully hidden faces."""
    ep = info["episode"]
    color = info["source"]
    key = "observation/main/rgb"
    spans = list(holds(a["proprio"][:, 6] < 180))
    rows = []
    for st, en in spans:
        prev = p0
        for start in range(st, en, 64):
            sl = slice(start, min(en, start+64))
            x, y = a[key][sl], b[key][sl]
            old = prior[key][sl] if prior is not None else None
            for j, source in enumerate(x):
                t = start+j
                found = locate(source, color, prev)
                if found is None:
                    rows.append([t, 0, 0, 0, 0, None])
                    continue
                cx, cy, region, mask = found
                prev = cx, cy
                current = check_frame(y[j], found)
                previous = check_frame(old[j], found) if old is not None else None
                rows.append([t, int(round(cx)), int(round(cy)), int(mask.sum()), current, previous])
    valid = [z for z in rows if z[3] >= 7]
    missed = [z[0] for z in valid if z[4]*2 < z[3]]
    baseline = [z[0] for z in valid if z[5] is not None and z[5]*2 < z[3]]
    hidden = [z[0] for z in rows if z[3] < 7]
    info["main_carry"] = {
        "closed_intervals_end_exclusive": spans, "evaluated": len(rows),
        "visible": len(valid), "small_or_occluded": intervals(hidden),
        "flagged": intervals(missed), info["prior_tag"] + "_flagged": intervals(baseline),
        "columns": ["frame", "x", "y", "raw_pixels", "red_pixels", info["prior_tag"] + "_red_pixels"],
        "rows": rows,
    }
    # The yellow end cap on the gripper is the sole yellow patch identified
    # by the source tracker at EP19/372. Require exact original AND result.
    reviewed = {(19, 372): "97655067819044fce5403970a76e6901c6d7149410c99747e281a518340ef17d"}
    remaining = []
    for t in missed:
        digest = sha256(a[key][t].tobytes()+b[key][t].tobytes()).hexdigest()
        if digest == reviewed.get((ep, t)):
            info["main_carry"].setdefault("reviewed", {})[t] = digest
        else:
            remaining.append(t)
    if remaining:
        info["issues"].append(["main_carry", intervals(remaining)])
