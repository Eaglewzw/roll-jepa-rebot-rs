"""Independent, dataset-specific checks on the generated HDF5 tensors.

Does not import the recoloring code or its masks. Test manually checked main
camera landmarks, continuous wrist sequences and fixed regression crops.
"""
import argparse
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import cv2
import h5py
import numpy as np

if __package__:
    from . import audit_main_carry as main_carry
else:
    import audit_main_carry as main_carry

# Source and destination centers in main frame 5. These landmarks were
# visually checked in the original 60-episode, 224px letterboxed source (both splits).
CENTERS = {
    0: (135, 96, 113, 134),
    1: (144, 96, 131, 145),
    2: (113, 152, 107, 125),
    3: (108, 146, 114, 109),
    4: (102, 134, 114, 112),
    5: (127, 148, 114, 106),
    6: (123, 155, 101, 106),
    7: (128, 86, 116, 134),
    8: (136, 125, 96, 122),
    9: (174, 86, 111, 140),
    10: (91, 109, 119, 141),
    11: (138, 92, 117, 137),
    12: (137, 107, 86, 129),
    13: (152, 93, 110, 133),
    14: (139, 101, 115, 152),
    15: (113, 104, 115, 140),
    16: (162, 88, 119, 142),
    17: (98, 101, 114, 143),
    18: (130, 109, 99, 147),
    19: (164, 98, 113, 95),
    20: (102, 151, 114, 108),
    21: (57, 121, 105, 127),
    22: (71, 110, 113, 129),
    23: (157, 90, 114, 128),
    24: (86, 97, 114, 130),
    25: (80, 86, 114, 129),
    26: (160, 104, 99, 140),
    27: (127, 117, 98, 140),
    28: (102, 84, 97, 140),
    29: (81, 93, 97, 140),
    30: (190, 86, 102, 150),
    31: (187, 93, 103, 149),
    32: (186, 88, 103, 152),
    33: (195, 112, 103, 151),
    34: (190, 95, 103, 151),
    35: (184, 94, 102, 146),
    36: (183, 97, 96, 155),
    37: (187, 108, 94, 134),
    38: (121, 114, 94, 131),
    39: (120, 156, 96, 128),
    40: (110, 152, 96, 127),
    41: (112, 97, 97, 136),
    42: (123, 98, 72, 135),
    43: (133, 99, 108, 139),
    44: (142, 97, 98, 134),
    45: (150, 101, 99, 141),
    46: (167, 96, 99, 127),
    47: (144, 100, 104, 130),
    48: (159, 102, 103, 135),
    49: (150, 98, 98, 138),
    50: (156, 95, 99, 133),
    51: (123, 92, 98, 134),
    52: (156, 93, 98, 134),
    53: (94, 117, 98, 135),
    54: (130, 95, 95, 138),
    55: (149, 101, 98, 136),
    56: (120, 101, 98, 136),
    57: (157, 92, 98, 137),
    58: (104, 101, 101, 143),
    59: (109, 99, 100, 149),
}
# Additional, unstacked blocks on the main view at frame 5.
EXTRAS = {
    1: [(99, 116, "green")], 14: [(72, 112, "yellow")],
    38: [(92, 102, "light_blue"), (125, 146, "dark_blue"), (89, 171, "green")],
    39: [(92, 103, "light_blue"), (119, 110, "dark_blue"), (86, 160, "green")],
    40: [(92, 103, "light_blue"), (119, 110, "dark_blue"), (75, 148, "red")],
    41: [(72, 135, "yellow")], 42: [(103, 137, "light_blue")],
    43: [(81, 136, "light_blue")],
}
SRC = Path("data/rebot_b601_rs_hdf5_224_letterbox")
DST = Path("data/rebot_b601_rs_red_green")
INSTRUCTION = "stack the red block on the green block"
SLUG = "task_00_stack_the_red_block_on_the_green_block"
SUITE = "rebot_b601_rs"
STATS = "rebot_b601_stats_proprio7.json"
HUES = {"red": (164, 7), "green": (74, 92), "yellow": (19, 35),
        "light_blue": (93, 99), "dark_blue": (100, 114)}

# Small visible faces of the green receiving block. Coordinates are
# (frame, x, y) in the padded image, independently inspected on the original.
BASE_POINTS = {
    1: [(466, 108, 179)],
    2: [(290, 184, 145), (722, 150, 173), (728, 152, 167)],
    4: [(315, 112, 170), (335, 137, 137), (340, 141, 135), (345, 143, 124)],
    5: [(336, 107, 128), (356, 91, 140), (361, 93, 132), (366, 92, 125)],
    6: [(396, 113, 165)],
    13: [(184, 1, 108)],
    14: [(274, 112, 122)],
    15: [(420, 108, 167)],
    16: [(324, 113, 170)],
    17: [(245, 35, 193)],
    18: [(1230, 59, 189)],
    20: [(154, 180, 190)],
    21: [(390, 105, 171), (410, 104, 170), (415, 104, 170), (420, 104, 167), (351, 75, 171)],
    22: [(263, 109, 181)],
    23: [(322, 131, 178)],
    24: [(238, 52, 176)],
    25: [(208, 61, 166)],
    32: [(466, 114, 125)],
    34: [(654, 105, 170)],
    41: [(268, 108, 193)],
    47: [(201, 3, 103)],
    54: [(167, 3, 103)],
    55: [(249, 130, 138), (250, 130, 139), (253, 129, 137), (255, 129, 128)],
    57: [(260, 118, 137)],
}
STATIC = {
    # camera, frame, x, y, width, height
    16: [("main", 230, 188, 74, 22, 18)],
    18: [("main", 5, 97, 154, 6, 4), ("main", 1404, 100, 154, 6, 8),
         ("main", 1146, 86, 128, 9, 8), ("main", 1264, 118, 129, 11, 29),
         ("wrist", 49, 43, 30, 19, 17)],
    # Fixed wood-only patches where the red-to-green conversion flashed.
    26: [("wrist", 39, 78, 116, 11, 44), ("wrist", 42, 78, 116, 11, 44)],
    27: [("wrist", 48, 2, 120, 23, 32)],
    28: [("wrist", 50, 16, 55, 44, 39)],
    29: [("wrist", 202, 57, 144, 3, 6)],
    35: [("main", 373, 137, 95, 9, 11), ("main", 373, 113, 158, 19, 15)],
    36: [("main", 488, 110, 162, 12, 8)],
    37: [("wrist", 189, 110, 122, 15, 4)],
    51: [("wrist", 137, 60, 108, 21, 27), ("wrist", 142, 60, 108, 21, 27)],
    52: [("wrist", 32, 57, 172, 45, 24)],
    53: [("wrist", 46, 85, 182, 35, 13), ("wrist", 47, 85, 182, 35, 13)],
}
WINDOW = {1: [20, 30], 2: [90], 3: [20], 13: [20, 25], 17: [20],
          18: [25], 20: [29, 30]}

# Independently localized in raw frames where the target faded to its
# original color over several consecutive frames, even without hard cuts.
# Each tuple is episode, frame, column, row; all are the picked block
# except episode 40 (the yellow receiving block).
DRIFT_POINTS = {
    "main": [(15, 251, 116, 130), (19, 98, 164, 92), (18, 1028, 88, 174),
             (28, 407, 97, 134), (33, 342, 193, 111), (39, 288, 96, 124),
             (46, 510, 99, 124), (49, 73, 150, 93), (55, 218, 98, 134), (56, 178, 120, 99),
             (18, 1146, 88, 172)],
    "wrist": [(14, 102, 130, 171), (40, 74, 103, 48), (46, 191, 129, 149),
              (46, 191, 113, 158), (56, 39, 56, 180)],
}

# Hand-reviewed wood above the held yellow block. The digest protects
# against applying this decision to different footage. Each tuple contains
# start/end frame, first wood row, first block row and the original digest
# (including the first block row) for x=99..120 in the padded wrist view.
WOOD = {
    26: (135, 142, 128, 137, "7afa059b4924af5fde29cfa4669f4357b94a6eabd7239f2509efc8e97c49fb79"),
    37: (192, 193, 127, 129, "ca267fc56fe526bc9f45c2d1437373ae1102da89ace3d1c68551fc4a9da6f4a3"),
    38: (194, 198, 123, 126, "6cb385f0fcf7a673682a45aa80a072283351a0b2904591eac22ea5c5f07fd1f1"),
    49: (158, 160, 130, 132, "5f659d3d56126e55fa4cefefc6edc41e5198c9f5fa1cf0f2414ff2124116cca0"),
}

# Watch the previously reported edge locations, even if their area is
# below the automatic threshold. They remain in the visual contact sheet.
BORDERS = [(26, 143), (36, 697), (37, 189), (37, 243), (49, 184), (49, 185)]
# Only these two manually verified alerts are eligible for reclassification.
# Each digest covers the entire input AND output scoring crop, so a single
# changed byte in a future run reinstates ordinary alerts.
WOOD_REVIEW = {
    (26, 136): {
        "bfb6a91cacdf7a85cbb4415254ad76abe799856f673a104824c15d7cd28d6eb9",  # v1
        "a3742a02a4374379e8807b729cf90f7eb4b096002d4797a721eed8b0a97e4bed",  # v2
    },
    (26, 137): {
        "894c7b180d3473677ac1ecec09fd2108941d86445e1983c300a1334e116dc256",  # v1
        "88a0498cde2adbf26d4acd95eea6fbf798882eebfced96cff9f8ae5cc5baf6a3",  # v2
    },
}


def as_hsv(a):
    return cv2.cvtColor(a.reshape(-1, a.shape[-2], 3), cv2.COLOR_RGB2HSV).reshape(a.shape)


def hue(h, color):
    lo, hi = HUES[color]
    return (h >= lo) | (h <= hi) if lo > hi else (h >= lo) & (h <= hi)


def parse(instruction):
    a, b = instruction.removeprefix("stack the ").removesuffix(" block").split(" block on the ")
    return a.replace(" ", "_"), b.replace(" ", "_")


def check(condition, path, test):
    if not condition:
        raise ValueError(f"{path}: {test}")


# Raw wrist landmarks for the newly exposed faces. Green targets in EP3,
# EP5 and EP47 are the receiving block. All other locations should be red.
WRIST_POINTS = [
    (3, 35, 163, 193), (5, 103, 219, 69), (5, 137, 218, 67),
    (14, 55, 109, 165), (14, 88, 109, 180), (14, 103, 150, 152),
    (14, 109, 180, 166), (15, 468, 49, 83), (15, 470, 5, 77),
    (16, 30, 88, 189), (32, 28, 151, 151), (35, 61, 104, 103),
    (35, 61, 106, 112), (36, 47, 91, 119), (36, 47, 93, 129),
    (41, 47, 54, 178), (41, 56, 163, 139), (47, 80, 6, 142),
    (51, 31, 105, 162), (53, 26, 13, 172), (53, 30, 48, 144),
    (57, 33, 108, 187), (6, 88, 51, 192), (29, 45, 68, 128),
    (45, 66, 136, 157), (4, 61, 93, 137), (6, 110, 119, 188),
    (23, 58, 124, 150), (29, 45, 67, 126), (32, 105, 34, 91),
    (45, 115, 94, 166), (46, 90, 134, 104), (51, 41, 125, 124),
    (54, 38, 90, 152),
]

# Only these short, localized segments may differ from the previous wrist
# frames. Bounds are inclusive in time, exclusive for right/lower pixel.
WRIST_REPAIRS = {
    3: [(32, 38, 158, 188, 169, 196)],
    4: [(30, 32, 6, 169, 21, 179), (37, 37, 62, 167, 80, 179),
        (43, 73, 89, 131, 114, 159), (153, 170, 49, 137, 67, 159)],
    5: [(92, 155, 207, 47, 224, 89)],
    6: [(81, 90, 49, 178, 65, 196), (108, 117, 117, 180, 129, 196)],
    14: [(55, 55, 107, 159, 112, 172), (85, 93, 106, 173, 111, 196),
         (103, 111, 147, 148, 185, 172)],
    15: [(468, 470, 0, 57, 55, 101)],
    16: [(28, 32, 81, 179, 100, 196)],
    23: [(43, 72, 111, 138, 147, 196)],
    29: [(37, 59, 10, 117, 104, 155), (65, 77, 119, 154, 145, 193)],
    32: [(27, 40, 12, 113, 163, 180), (68, 136, 5, 78, 151, 152),
         (142, 166, 68, 94, 140, 132)],
    35: [(58, 67, 88, 91, 128, 134)],
    36: [(40, 54, 76, 105, 106, 141)],
    41: [(47, 51, 51, 166, 100, 187), (52, 55, 109, 144, 154, 167),
         (56, 66, 149, 114, 205, 151)],
    45: [(44, 77, 89, 120, 160, 196), (89, 93, 93, 122, 108, 149),
         (100, 131, 76, 142, 129, 175)],
    46: [(40, 123, 61, 96, 162, 196)],
    47: [(74, 86, 0, 116, 11, 167), (92, 102, 0, 92, 4, 116), (111, 118, 0, 53, 7, 79)],
    51: [(27, 80, 66, 81, 143, 195)],
    53: [(26, 27, 9, 170, 17, 176), (29, 30, 41, 140, 54, 151)],
    54: [(26, 60, 71, 119, 139, 196), (103, 132, 92, 147, 138, 177)],
    57: [(31, 66, 100, 113, 137, 196)],
}


def compare_wrist(info, prev, out, start):
    if np.array_equal(prev, out):
        return
    ranges = WRIST_REPAIRS.get(info["episode"], ())
    delta = np.abs(prev.astype(np.int16) - out).max(-1)
    for j in np.flatnonzero(delta.any((1, 2))):
        t = int(start+j)
        yy, xx = np.nonzero(delta[j])
        row = [t, int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1),
               len(xx), int(delta[j].max())]
        info.setdefault("wrist_edits", []).append(row)
        if not any(lo <= t <= hi and row[1] >= x and row[2] >= y
                   and row[3] <= right and row[4] <= bottom
                   for lo, hi, x, y, right, bottom in ranges):
            info["issues"].append(["unapproved_wrist_edit", *row])


def check_entries(info, a, b, prior):
    for e, t, x, y in WRIST_POINTS:
        if info["episode"] != e:
            continue
        color = "green" if e in (3, 5, 47) else "red"
        scores = []
        for file in (a, prior, b):
            if file is None:
                scores.append(None)
                continue
            patch = file["observation/wrist/rgb"][t, y-1:y+2, x-1:x+2]
            h, s, _ = cv2.split(as_hsv(patch))
            scores.append(int((hue(h, color) & (s > 30)).sum()))
        info.setdefault("wrist_entries", []).append([t, x, y, color, *scores])
        if scores[-1] < 5:
            info["issues"].append(["wrist_entry", t, x, y, color, scores[-1]])


def inspect_camera(src, dst, camera, path, identity, times, prior=None, result=None):
    """Scan both views in bounded batches including every padding row."""
    a, b = [d[f"observation/{camera}/rgb"] for d in (src, dst)]
    check(a.shape == b.shape == (len(src["action"]), 224, 224, 3)
          and a.dtype == b.dtype == np.uint8, path, camera + " shape or type")
    raw, out = [], []
    for t in range(0, len(a), 64):
        stop = min(t + 64, len(a))
        x, y = a[t:stop], b[t:stop]
        check((y[:, :28] == 114).all() and (y[:, 196:] == 114).all(),
              path, f"{camera} letterbox at {t}:{stop}")
        if identity:
            check(np.array_equal(x, y), path, f"{camera} identity at {t}:{stop}")
        if result is not None and result["prior_tag"] == "v3" and prior is not None:
            previous = prior[f"observation/{camera}/rgb"][t:stop]
            if not np.array_equal(previous, y):
                change = np.abs(previous.astype(np.int16) - y).max(-1)
                for j in np.flatnonzero(change.any((1, 2))):
                    dy, dx = np.nonzero(change[j])
                    result.setdefault(camera + "_edits", []).append([
                        t+int(j), int(dx.min()), int(dy.min()), int(dx.max()+1),
                        int(dy.max()+1), len(dx), int(change[j].max())])
        elif camera == "wrist" and prior is not None and result is not None:
            compare_wrist(result, prior["observation/wrist/rgb"][t:stop], y, t)
        if camera == "main" and result is not None:
            outside = main_carry.background(result, x[:, 28:196], y[:, 28:196],
                                            range(t, stop))
            if outside.max() > result.get("top_or_left_peak", 0):
                result["top_or_left_peak"] = int(outside.max())
                result["top_or_left_frame"] = t + int(outside.argmax())
        selected = times[(times >= t) & (times < stop)] - t
        if len(selected):
            raw.append(x[selected, 28:196])
            out.append(y[selected, 28:196])
    return np.concatenate(raw), np.concatenate(out)


def add_peak(r, key, times, values, limit):
    i = values.argmax()
    score, frame = int(values[i]), int(times[i])
    r[key] = dict(peak=score, frame=frame, above=int((values >= limit).sum()))
    if score >= limit:
        r["issues"].append([key, frame, score])


def review_wood_reflection(r, t, x, y, missed):
    """Retain the raw result. Reclassify only original, unchanged wood pixels."""
    lo, hi, row, top, expected = WOOD[r["episode"]]
    rows = slice(row - 122, top - 122)
    subset = (t >= lo) & (t < hi)
    source = x[subset, row-122:top-121]
    if sha256(source.tobytes()).hexdigest() != expected:
        r["issues"].append(["wood_review_required", lo])
        return
    v = source[:, :-1].max(-1)
    wood = (v <= 200) & (v - source[:, :-1].min(-1) <= 51)
    raw_hits = missed[subset].sum((1, 2))
    known = np.zeros_like(wood)
    for j, idx in enumerate(np.flatnonzero(subset)):
        fingerprints = WOOD_REVIEW.get((r["episode"], int(t[idx])), ())
        if sha256(x[idx].tobytes() + y[idx].tobytes()).hexdigest() in fingerprints:
            known[j] = missed[idx, rows] & wood[j]
            missed[idx, rows] &= ~known[j]
    r["reviewed_wood"] = {
        "source_sha256": expected, "frames": t[subset].tolist(),
        "wood_xyxy_exclusive": [99, row, 121, top],
        "raw_pixels": raw_hits.tolist(), "wood_pixels": known.sum((1, 2)).tolist(),
    }
    # Test the opposite error too. Repainting the table or losing the true
    # illuminated top edge must still fail within these exact same frames.
    painted = y[subset, rows].astype(int)
    red = painted[..., 0] - painted[..., 1] > 45
    add_peak(r, "red_on_wood", t[subset], red.sum((1, 2)), 5)
    h = as_hsv(y[subset, top-122:top-121])[..., 0]
    add_peak(r, "wrong_top_rim", t[subset], (~hue(h, "red")).sum((1, 2)), 3)


def carry(r, t, old, new, src, base):
    e = r["episode"]
    # All coordinates below refer to the 168 content rows (row 0 = image row 28).
    y0, y1 = (163, 167) if e == 23 else ((118, 125) if e == 42 else (112, 124))
    core = new[:, y0:y1, 104:116]
    h, s, v = as_hsv(core).transpose(3, 0, 1, 2)
    red = hue(h, "red") & (s >= 55) & (v >= 55)
    add_peak(r, "core_nonred_percent", t, np.rint((1-red.mean((1, 2))) * 100), 16)
    roi = np.s_[:, (153 if e == 23 else 94):(168 if e == 23 else 150), 99:121]
    x, y = old[roi], new[roi]
    unchanged = (x == y).all(-1)
    if src != "red":
        h, s, v = as_hsv(x).transpose(3, 0, 1, 2)
        c = v - x.min(-1)
        visible = hue(h, src) & (c > (32 if src == "yellow" else 41)) & (v > 62)
        missed = unchanged & visible
        raw_scores = missed.sum((1, 2))
        r["raw_carry_flags"] = [[int(t[i]), int(raw_scores[i])]
                                for i in np.flatnonzero(raw_scores >= 27)]
        if e in WOOD and src == "yellow":
            review_wood_reflection(r, t, x, y, missed)
        add_peak(r, "carry_source", t, missed.sum((1, 2)), 27)
    add_peak(r, "clipped_white", t, ((x.min(-1) > 219) & unchanged).sum((1, 2)), 15)
    r["carry_frames"] = len(t)


def contacts(r, t, raw, aug, cam, base):
    u, v = CENTERS[r["episode"]][2:]
    v -= 28
    roi = np.s_[:, v-8:v+11, u-10:u+10] if cam == "main" else np.s_[:, 76:166, 60:165]
    x, y = raw[roi], aug[roi]
    h, s, val = as_hsv(x).transpose(3, 0, 1, 2)
    if base == "red":
        red = x[..., 0].astype(int)
        vis = (red - x[..., 1] > 34) & (red - x[..., 2] > 17) & (val >= 75)
    else:
        floor = {"yellow": 40, "dark_blue": 72, "light_blue": 72}[base]
        vis = hue(h, base) & (val > 88) & (val - x.min(-1) > floor)
    missed = ((x == y).all(-1) & vis).sum((1, 2))
    total = vis.sum((1, 2))
    small = np.where(missed > total * .55, missed, 0)
    add_peak(r, cam + "_base", t, small, 7 if cam == "main" else 15)
    r[cam + "_contacts"] = len(t)


def shaded_base(r, a, b):
    """Inspect dim blue receiving faces after settling; HSV alone can miss them."""
    if "blue" not in r["base"]:
        return
    x, y = CENTERS[r["episode"]][2:]
    key = "observation/main/rgb"
    crop = np.s_[-20:, y-4:y+9, x-9:x+9]
    raw, out = a[key][crop], b[key][crop]
    blue = (raw[..., 2].astype(int) - raw[..., 0] > 35) & (raw[..., 2] > 65)
    same = blue & (raw == out).all(-1)
    n = len(a[key])
    add_peak(r, "shaded_blue", np.arange(n-20, n), same.sum((1, 2)), 7)


def main_centers(r, pic, mapping):
    x, y, u, v = CENTERS[r["episode"]]
    entries = [(x, y, "red"), (u, v, "green")]
    for a, b, color in EXTRAS.get(r["episode"], []):
        if mapping[color] in ("red", "green"):
            r["issues"].append(["distractor_collision", a, b, color])
        entries.append((a, b, mapping[color]))
    for x, y, color in entries:
        h, s, v = cv2.split(as_hsv(pic[y-29:y-26, x-1:x+2]))
        n = int((hue(h, color) & (s > 50) & (v > 50)).sum())
        if n < 5:
            r["issues"].append(["main_center", 5, x, y, color, n])
    r["distractors"] = len(entries)-2


def regressions(r, a, b):
    e = r["episode"]
    view = b["observation/wrist/rgb"]
    # The overhead window is visible, with no blocks, throughout the first
    # 11 and last 10 wrist frames of all 60 recordings.
    t = np.r_[0:11, len(view)-10:len(view)]
    x, y = [np.concatenate([v[:11], v[-10:]]).astype(np.int16)
            for v in (a["observation/wrist/rgb"], view)]
    add_peak(r, "window", t, (np.abs(x-y).max(-1) > 20).sum((1, 2)), 5)
    if e == 0:
        roi = np.s_[155:196, 160:170, 99:121]
        raw = a["observation/wrist/rgb"][roi].astype(int)
        final = view[roi].astype(int)
        blue = (final[..., 2] - final[..., 0] > 28).sum((1, 2))
        r["blue_before_175"] = int((raw[20, ..., 2] - raw[20, ..., 0] > 28).sum())
        r["blue_after_175"] = int(blue[20])
        add_peak(r, "blue_side", np.arange(155, 196), blue, 1)
    if e == 26:
        # The top edge moves up as the wrist approaches. Keep the original
        # transition check separate from the reviewed residuals at 135..141.
        roi = np.s_[142:144, 122:136, 99:121]
        raw = a["observation/wrist/rgb"][roi]
        output = view[roi].astype(int)
        v = raw.max(-1)
        wood = (v <= 207) & (v - raw.min(-1) <= 50)
        red = (output[..., 0] - output[..., 1] > 45) & wood
        add_peak(r, "transition_red_on_wood", np.arange(142, 144), red.sum((1, 2)), 5)
        r["transition_red_xy_143"] = (np.argwhere(red[1])[:, ::-1] + [99, 122]).tolist()
    for t, x, y in BASE_POINTS.get(e, []):
        h, s, v = cv2.split(as_hsv(view[t, y-1:y+2, x-1:x+2]))
        n = int((hue(h, "green") & (s > 30)).sum())
        r.setdefault("green_base", {})[t] = n
        if n < 5:
            r["issues"].append(["green_base", t, x, y, n])
    for cam, points in DRIFT_POINTS.items():
        for ep, t, x, y in points:
            if ep != e:
                continue
            target = "green" if ep == 40 else "red"
            region = b[f"observation/{cam}/rgb"][t, y-1:y+2, x-1:x+2]
            h, s, v = cv2.split(as_hsv(region))
            n = int((hue(h, target) & (s > 30)).sum())
            r.setdefault("drift_points", []).append([cam, t, x, y, target, n])
            if n < 5:
                r["issues"].append(["drift_point", cam, t, x, y, target, n])
    static = STATIC.get(e, []) + [("wrist", t, 0, 28, 224, 168) for t in WINDOW.get(e, [])]
    for cam, t, x, y, w, h in static:
        key = f"observation/{cam}/rgb"
        rgn = np.s_[t, y:y+h, x:x+w]
        diff = np.abs(a[key][rgn].astype(int) - b[key][rgn])
        n = int((diff.max(-1) > 20).sum())
        r.setdefault("static", []).append([cam, t, n])
        if n > 4:
            r["issues"].append(["static", cam, t, x, y, n])


def audit(job):
    p, out, version, directory, *refs = job
    e = int(p.stem[8:])
    info = dict(episode=e, modified_ns=out.stat().st_mtime_ns, issues=[])
    with h5py.File(p) as a, h5py.File(out) as b, ExitStack() as stack:
        prior = stack.enter_context(h5py.File(refs[0])) if refs and refs[0] else None
        v4 = version == "red_green_letterbox_v4"
        v3 = v4 or version == "red_green_letterbox_v3"
        info["prior_tag"] = "v3" if v4 else "v2"
        if prior is not None:
            check(prior.attrs["augmentation"] == "red_green_letterbox_" + info["prior_tag"], out, "prior version")
            info["prior_compared"] = True
        src, base = parse(a.attrs["instruction"])
        split = p.parents[1].name
        required = {"episode_index": e, "task_index": 0, "task_slug": SLUG, "instruction": INSTRUCTION,
                    "orig_task_id": a.attrs["task_index"], "original_instruction": a.attrs["instruction"],
                    "augmentation": version, "resize_mode": "letterbox", "split": split,
                    "is_recolored": a.attrs["instruction"] != INSTRUCTION}
        for key, value in required.items():
            check(b.attrs[key] == value, out, key)
        check(tuple(b.attrs["source_size"]) == (640, 480), out, "source size")
        mapping = json.loads(b.attrs["color_mapping_json"])
        check(set(mapping) == set(mapping.values()) == set(HUES)
              and mapping[src] == "red" and mapping[base] == "green", out, "color mapping")
        for k in ("action", "proprio"):
            check(np.array_equal(a[k][()], b[k][()]) and a[k].dtype == b[k].dtype, out, k)
        identity = a.attrs["instruction"] == INSTRUCTION
        g = a["proprio"][:, 6] < 180
        opened = np.flatnonzero(g[:-1] & ~g[1:])+1
        closed = np.flatnonzero(~g[:-1] & g[1:])+1
        en = int(opened[-1])
        st = int(closed[closed < en][-1])
        info.update(source=src, base=base, frames=len(g), split=split, identity=bool(identity),
                    close=st, release=en)
        regressions(info, a, b)
        shaded_base(info, a, b)
        if v3:
            check_entries(info, a, b, prior)
            main_carry.review_top(a, b, info)
            main_carry.scan(a, b, prior, info, CENTERS[e][:2])
            main_carry.check_shadow(a, b, prior, info, CENTERS[e][2:])
        rows = []
        for cam in ("main", "wrist"):
            key = [5, st-5, st+10, (st+en)//2, en-20, en, en+6, len(g)-5]
            held = np.arange(st+10, en-10)
            touch = np.arange(en+4, len(g), 4) if cam == "main" else np.arange(en-65, en+24, 2)
            times = np.unique(np.r_[key, touch, held if cam == "wrist" else []]).astype(int)
            x, y = inspect_camera(a, b, cam, out, identity, times, prior, info if v3 else None)
            if cam == "main":
                main_centers(info, y[np.searchsorted(times, 5)], mapping)
                if v3 and info.get("top_or_left_peak", 0):
                    info["issues"].append(["main_background", info["top_or_left_frame"], info["top_or_left_peak"]])
                elif not v3 and (not np.array_equal(x[:, :39], y[:, :39]) or
                                 not np.array_equal(x[:, :, :35], y[:, :, :35])):
                    info["issues"].append(["main_background"])
                show = [5, (st+en)//2, len(g)-5]
                crop = np.s_[36:154, 36:211]
            else:
                idx = np.searchsorted(times, held)
                carry(info, held, x[idx], y[idx], src, base)
                show = [(st+en)//2, en-20, en+6]
                crop = np.s_[63:, 57:162]
            if base != "green":
                idx = np.searchsorted(times, touch)
                contacts(info, touch, x[idx], y[idx], cam, base)
            for t in show:
                i = np.searchsorted(times, t)
                pair = np.hstack([x[i][crop], y[i][crop]])
                cv2.putText(pair, f"{e}/{t}", (2, 10), 0, .32, (250, 250, 250))
                rows.append(pair)
        panel = np.vstack([np.hstack(rows[:3]), cv2.resize(np.hstack(rows[3:]), (1050, 175))])
        cv2.imwrite(str(directory / f"ep{e:02d}.png"), panel[..., ::-1])
    (directory / f"ep{e:02d}.json").write_text(json.dumps(info, indent=2))
    return info


def check_mapping(root, target, records, version):
    original, meta = [json.loads((d / "task_mapping.json").read_text()) for d in (root, target)]
    for k in ("resize_mode", "source_size", "image_size", "joint_names", "camera_names"):
        check(meta[k] == original[k], target, k)
    check(meta["augmentation"] == version and meta["suite_name"] == SUITE
          and meta["total_tasks"] == len(meta["tasks"]) == 1, target, "single-task mapping")
    task = meta["tasks"][0]
    check(task["task_id"] == 0 and task["instruction"] == INSTRUCTION and task["task_slug"] == SLUG
          and (task["src_color"], task["tgt_color"]) == ("red", "green"), target, "task 0")
    for key, split, count in (("train", "demo_clean", 49), ("val", "demo_val", 11)):
        found = [r for r in records if r["split"] == split]
        ids = [r["episode"] for r in found]
        k = key + "_episodes"
        check(len(ids) == meta[key + "_episode_count"] == count, target, key + " count")
        check(ids == sorted(original[k]) == sorted(meta[k]) == sorted(task[k]), target, k)
        check(sum(r["frames"] for r in found) == meta[key + "_frames"], target, key + " frames")
    old, new = [json.loads((d / STATS).read_text())["libero"] for d in (root, target)]
    stats = new["meta"]
    check(stats["split"] == "demo_clean" and stats["valid_files"] == 49
          and stats["total_frames"] == meta["train_frames"] == 29107
          and stats["color_space"] == "RGB" and stats["resize_mode"] == "letterbox",
          target, "stats split")
    for key in ("action", "proprio"):
        check(old[key] == new[key], target, "stats " + key)


def gallery(records, directory):
    panels = [cv2.imread(str(directory / f"ep{r['episode']:02d}.png")) for r in records]
    for label, region in (("start", np.s_[:118, :350]), ("carry", np.s_[118:, :350]),
                          ("release", np.s_[118:, 700:]), ("stack", np.s_[:118, 700:])):
        rows = []
        for i in range(0, len(panels), 6):
            pairs = [cv2.resize(p[region], (240, 81 if label in ("start", "stack") else 120),
                                interpolation=cv2.INTER_AREA) for p in panels[i:i+6]]
            rows.append(np.hstack(pairs))
        cv2.imwrite(str(directory / f"{label}.png"), np.vstack(rows))


def detail_panels(paths, outputs, directory):
    # Every pair uses the same ROI on both views of the same source frame.
    samples = {
        "known": [(0, 175), (0, 228), (56, 236), (56, 239)],
        "borders": BORDERS,
        "wood": [(26, i) for i in range(135, 145)],
        "rims": [(37, 189), (37, 192), (38, 194), (38, 195),
                 (38, 196), (38, 197), (49, 158), (49, 159)],
        "entry": [(1, 466), (13, 184), (17, 245), (18, 1230), (20, 154),
                  (22, 263), (24, 238), (25, 208), (41, 268), (21, 351),
                  (47, 201), (54, 167)],
    }
    for label, cases in samples.items():
        pairs = []
        full = label == "entry"
        crop = np.s_[28:196, :] if full else np.s_[108:196, 68:156]
        for e, t in cases:
            with h5py.File(paths[e]) as a, h5py.File(outputs[e]) as b:
                pair = np.hstack([z["observation/wrist/rgb"][t][crop] for z in (a, b)])
            if not full:
                pair = cv2.resize(pair, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
            for color, weight in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(pair, f"{e}/{t}", (3, 16), 0, .45, color, weight)
            pairs.append(pair)
        panel = np.vstack([np.hstack(pairs[i:i+2]) for i in range(0, len(cases), 2)])
        cv2.imwrite(str(directory / f"{label}.png"), panel[:, :, ::-1])


def change_panels(paths, refs, outputs, records, directory):
    """Compare raw, previous and current frames for every carry alert episode."""
    old, new = ("v3", "v4") if records[0]["prior_tag"] == "v3" else ("v2", "v3")
    def draw(name, cam, rows):
        cards = []
        n, scale = (34, 4) if cam == "main" else (74, 2)
        for ep, t, x, y in rows:
            top, left = np.clip(y-n//2, 28, 196-n), np.clip(x-n//2, 0, 224-n)
            frames = []
            for catalog in (paths, refs, outputs):
                with h5py.File(catalog[ep]) as f:
                    frames.append(f[f"observation/{cam}/rgb"][t, top:top+n, left:left+n])
            image = cv2.resize(np.hstack(frames), None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_NEAREST)
            bar = np.full((22, image.shape[1], 3), 32, np.uint8)
            cv2.putText(bar, f"EP{ep:02d}  {cam}  {t}    original / {old} / {new}", (6, 16), 0, .48,
                        (246, 246, 246))
            cards.append(np.vstack((bar, image)))
        if not cards:
            return
        while len(cards) % 3:
            cards.append(np.zeros_like(cards[0]))
        grid = np.vstack([np.hstack(cards[i:i+3]) for i in range(0, len(cards), 3)])
        cv2.imwrite(str(directory / f"{name}.png"), grid[:, :, ::-1])

    carry_cases = []
    for item in records:
        flagged = [row for row in item["main_carry"]["rows"]
                   if row[3] >= 7 and row[5]*2 < row[3]]
        if flagged:
            row = max(flagged, key=lambda z: z[3]-z[5])
            carry_cases.append((item["episode"], *row[:3]))
    if (19, 372, 116, 110) not in carry_cases:
        carry_cases.append((19, 372, 116, 110))
    draw("main_visible", "main", carry_cases)
    draw("main_ep00", "main", [(0, t, 134, 72) for t in range(168, 177)])
    draw("main_shadow", "main", [(r["episode"], z["peak_frame"], z["x"], z["y"])
                                  for r in records for z in r.get("main_shadows", [])])
    draw("main_spots", "main", [(e, t, *CENTERS[e][2:]) for e, t in
                               [(7, 275), (9, 304), (10, 218), (15, 254), (19, 321),
                                (21, 379), (41, 328), (49, 220), (57, 195), (58, 448)]]
         + [(1, 306, 133, 162), (5, 139, 127, 152), (23, 178, 158, 91),
            (28, 93, 102, 87), (56, 197, 119, 101)])
    draw("wrist_spots", "wrist", sorted(WRIST_POINTS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", default=SRC, type=Path)
    parser.add_argument("--output-root", default=DST, type=Path)
    parser.add_argument("--prior-root", type=Path, help="Previous HDF5 dataset for pixel differences and same-patch comparisons")
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--version", default="red_green_letterbox_v4")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root, target = args.input_root, args.output_root
    directory = args.report_dir or target / "review/quality"
    directory.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    paths = sorted((root / SUITE).glob("*/*/data/*.hdf5"), key=lambda p: p.name)
    check([int(p.stem[8:]) for p in paths] == list(range(60)), root, "original episode IDs")
    outputs = [target / SUITE / SLUG / p.parents[1].name / "data" / p.name for p in paths]
    check(set(outputs) == set((target / SUITE).rglob("*.hdf5")), target, "output episode IDs")
    mtimes = {p: p.stat().st_mtime_ns for p in [*outputs, target / STATS, target / "task_mapping.json"]}
    refs = ([args.prior_root / q.relative_to(target) for q in outputs]
            if args.prior_root else [None]*len(paths))
    mtimes.update({p: p.stat().st_mtime_ns for p in [*paths, *refs] if p})
    jobs = [(p, dest, args.version, directory, ref) for p, dest, ref in zip(paths, outputs, refs)]
    with ProcessPoolExecutor(args.workers) as pool:
        records = []
        for record in pool.map(audit, jobs):
            print(record["episode"], record["issues"], flush=True)
            records.append(record)
    check_mapping(root, target, records, args.version)
    gallery(records, directory)
    detail_panels(paths, outputs, directory)
    if args.version in ("red_green_letterbox_v3", "red_green_letterbox_v4") and args.prior_root:
        change_panels(paths, refs, outputs, records, directory)
    for p, stamp in mtimes.items():
        check(p.stat().st_mtime_ns == stamp, p, "file changed during audit")
    summary = {k: sum(r.get(k, 0) for r in records) for k in
               ("frames", "carry_frames", "main_contacts", "wrist_contacts", "distractors", "identity")}
    summary["reviewed_wood"] = [r["episode"] for r in records
                                if any(r.get("reviewed_wood", {}).get("wood_pixels", []))]
    summary["raw_carry_flags"] = sum(len(r.get("raw_carry_flags", [])) for r in records)
    if args.version in ("red_green_letterbox_v3", "red_green_letterbox_v4"):
        tag = records[0]["prior_tag"]
        verified = [r for r in records if r.get("prior_compared")]
        summary[f"wrist_{tag}_compared"] = len(verified)
        summary[f"wrist_{tag}_identity"] = sum("wrist_edits" not in r for r in verified)
        summary[f"wrist_{tag}_changes"] = {
            r["episode"]: main_carry.intervals([z[0] for z in r["wrist_edits"]])
            for r in verified if "wrist_edits" in r}
        summary["wrist_edited_frames"] = sum(len(r.get("wrist_edits", [])) for r in verified)
        summary["wrist_entry_points"] = sum(len(r.get("wrist_entries", [])) for r in records)
        if tag == "v3":
            summary["main_edited_frames"] = sum(len(r.get("main_edits", [])) for r in verified)
            summary["main_v3_changes"] = {
                r["episode"]: main_carry.intervals([row[0] for row in r["main_edits"]])
                for r in verified if "main_edits" in r}
        for key in ("visible", "evaluated"):
            summary["main_" + key] = sum(r["main_carry"][key] for r in records)
        for key in ("flagged", tag + "_flagged"):
            summary["main_" + key] = {r["episode"]: r["main_carry"][key] for r in records
                                     if r["main_carry"][key]}
    summary.update(version=args.version, files=len(records), issues=[r["episode"] for r in records if r["issues"]],
                   drift_points=sum(len(r.get("drift_points", [])) for r in records),
                   window_frames=21*len(records),
                   green_points=sum(len(r.get("green_base", {})) for r in records),
                   static_points=sum(len(r.get("static", [])) for r in records))
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)
    if summary["issues"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
