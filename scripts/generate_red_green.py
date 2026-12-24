"""Convert the 60 letterboxed ReBot recordings to one red-on-green task.

Only mask detection runs in calibrated square coordinates. Project its
per-pixel ownership back to 224x168 before touching native RGB values.
Retain all original episode indices, split assignments and robot data.
"""

import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import h5py
import numpy as np
from scripts.calculate_stats_roll_jepa import summarize
from scripts.rebot_edges import refine_boundaries, refine_shadows

ALL_COLORS = ("red", "yellow", "green", "light_blue", "dark_blue")

# Calibrated on the two 224px training views. Hue uses OpenCV's 0..179 scale.
# Each row gives the typical hue, saturation and value of a lit block face.
PROFILES = {
    "main": {
        "red": (175, 164, 203), "yellow": (28, 107, 227),
        "green": (89, 170, 199), "light_blue": (97, 178, 239),
        "dark_blue": (104, 200, 221),
    },
    "wrist": {
        "red": (176, 185, 200), "yellow": (27, 103, 237),
        "green": (86, 194, 178), "light_blue": (96, 206, 237),
        "dark_blue": (102, 222, 203),
    },
}
COOL = ("green", "light_blue", "dark_blue")
# Extra blocks visible in the main view of the 60-demo release.
DISTRACTORS = {
    1: ("green",), 14: ("yellow",), 38: COOL, 39: COOL,
    40: ("red", "light_blue", "dark_blue"), 41: ("yellow",),
    42: ("light_blue",), 43: ("light_blue",),
}
VERSION = "red_green_letterbox_v3"
TASK = "stack the red block on the green block"
SLUG = "task_00_" + TASK.replace(" ", "_")
SUITE = "rebot_b601_rs"
STATS = "rebot_b601_stats_proprio7.json"
INPUT = Path("data/rebot_b601_rs_hdf5_224_letterbox")
OUTPUT = Path("data/rebot_b601_rs_red_green")
ACTIVE_ROWS = slice(28, 196)
INSTRUCTION_RE = re.compile(
    r"^stack the (.+?) block on the (.+?) block$", re.IGNORECASE
)


def parse_instruction_colors(instruction: str) -> tuple[str, str]:
    match = INSTRUCTION_RE.match(instruction.strip())
    if not match:
        raise ValueError(f"Cannot parse colors from instruction: {instruction!r}")
    src = match.group(1).strip().lower().replace(" ", "_")
    tgt = match.group(2).strip().lower().replace(" ", "_")
    if src not in ALL_COLORS or tgt not in ALL_COLORS or src == tgt:
        raise ValueError(f"Invalid color pair ({src!r}, {tgt!r}) from {instruction!r}")
    return src, tgt


def build_color_bijection(source, base):
    """Exchange colors as needed without creating a second red or green block."""
    mapping = {source: "red", base: "green"}
    for name in ALL_COLORS:
        if name not in mapping and name not in mapping.values():
            mapping[name] = name
    free = iter([c for c in ALL_COLORS if c not in mapping.values()])
    for name in ALL_COLORS:
        if name not in mapping:
            mapping[name] = next(free)
    return mapping


def _cool_labels(h, v, chroma, mask, colors, main, source):
    """Split touching cool blocks only if a second coherent core is visible."""
    if len(colors) == 1:
        return [(colors[0], mask)]
    # The lit faces are the best identifiers. Shaded sides of light blue can
    # appear darker/bluer than a dark blue top, especially in the wrist view.
    hue = cv2.medianBlur(h, 5 if not main else 3)
    lit = mask & (v > 115)
    if not lit.any():
        lit = mask
    anchors = PROFILES["main" if main else "wrist"]
    center = np.median(hue[lit])
    primary = min(colors, key=lambda c: abs(center - anchors[c][0]))
    if not main and source in colors:
        # A held block dominates the component between the two fingertips.
        # A small side face must not reclassify the middle of that block.
        if abs(center - anchors[source][0]) <= 3.5:
            primary = source
    result = np.zeros(mask.shape, np.uint8)
    for i, color in enumerate(colors, 1):
        if color == primary:
            continue
        mid = (anchors[color][0] + anchors[primary][0]) / 2
        lower = anchors[color][0] < anchors[primary][0]
        side = hue < mid if lower else hue > mid
        # Only allow an adjacent color. All three can co-occur with distractors.
        for other in colors:
            if other in (color, primary):
                continue
            boundary = (anchors[color][0] + anchors[other][0]) / 2
            side &= hue < boundary if anchors[color][0] < anchors[other][0] else hue > boundary
        other_mask = side & mask
        seeds = (np.abs(hue.astype(np.int16) - anchors[color][0]) <= 3) & other_mask
        # Letterbox interpolation can turn a green highlight cyan. A
        # competing blue object needs its own strongly colored core.
        if main and primary == "green" and color == "light_blue":
            seeds &= chroma > 95
        if set((primary, color)) == {"light_blue", "dark_blue"}:
            if color == "dark_blue":
                seeds &= (hue >= (104 if main else 102)) & (v > 95)
            else:
                seeds &= (hue <= (99 if main else 98)) & (v > 120)
        minimum = 5 if main else (10 if "green" in (primary, color) else 55)
        if seeds.sum() < minimum:
            continue
        count, labels, stats, _ = cv2.connectedComponentsWithStats(other_mask.astype(np.uint8))
        for k in range(1, count):
            x, y, w, z, area = stats[k]
            if area < minimum or min(w, z) < (2 if main else 3):
                continue
            part = labels == k
            if np.count_nonzero(part & seeds) >= minimum:
                result[part] = i
    return [(primary, mask & (result == 0))] + [
        (c, result == i) for i, c in enumerate(colors, 1) if c != primary and (result == i).any()
    ]


def _complete_faces(label, h, s, v, chroma, main, colors):
    """Recover low-chroma shadow faces and clipped highlights from solid cores.

    The wrist sees the front face below the lit top, often with less than
    half its chroma. Grow vertically in the footprint of an existing block.
    The receiver keeps its own label even where the two blocks touch.
    """
    if not np.any(label):
        return
    # Only accept low-confidence pixels which are connected to a stronger
    # detection. The narrow horizontal extent avoids spreading onto fingers.
    height = 5 if main else 20
    for name in colors:
        index = ALL_COLORS.index(name) + 1
        core = (label == index).astype(np.uint8)
        if not cv2.countNonZero(core):
            continue
        if name in COOL:
            lo, hi = {"green": (66, 94), "light_blue": (88, 108),
                      "dark_blue": (93, 119)}[name]
            match = (h >= lo) & (h <= hi) & (chroma >= 16) & (v >= 44)
            # Strongly tinted reflections in the metal are often almost
            # neutral. Permit dim ones only directly beneath a solid face.
            match &= (s > 64) | (chroma > 32)
            if main:
                match &= (h <= 102) | (chroma >= 59)
            if not main:
                # Finger ribs have cooler specular reflections than the block
                # and very low local value in the adjacent grooves.
                support = (h < 103) | (chroma >= 57) | (v > 103)
                support &= (v > 60) | (chroma > 36)
                support[140:204, 99:119] = True
                if colors[0] == name == "light_blue":
                    # The tips cast a shadow into the two side corners.
                    # Admit their bluish paint only inside the narrow opening.
                    support[135:191, 96:123] |= (v[135:191, 96:123] >= 54)
                match &= support
                match = cv2.morphologyEx(match.astype(np.uint8), cv2.MORPH_OPEN,
                                         np.ones((3, 3), np.uint8)).astype(bool)
        elif name == "yellow":
            match = ((h >= 18) & (h <= 35) & (chroma >= 36)) | (
                (h >= 16) & (h <= 34) & (s > 100) & (chroma >= 48)
            )
            match |= (v > 238) & (h >= 18) & (h <= 39) & (chroma >= 5)
            if not main:
                # A clipped highlight may lose even the last trace of hue.
                # Only treat it as paint in the constrained fingertip region.
                grip = np.s_[115:195, 87:130]
                match[grip] |= (v[grip] >= 245) & (s[grip] < 25)
        else:
            match = ((h >= 163) & (chroma >= 23)) | ((h <= 4) & (chroma >= 41))
        # Include cut-off side faces, but don't grow horizontally into the
        # gripper where the blue coating resembles the dark metal.
        radius = 1 if main else 2
        above = 3 if name in COOL else height
        near = cv2.dilate(core, np.ones((height + above + 1, 2*radius+1), np.uint8),
                          anchor=(radius, height))
        candidates = (label == 0) & match & (near != 0)
        if not candidates.any():
            continue
        count, groups = cv2.connectedComponents(core | candidates.astype(np.uint8))
        touched = np.bincount(groups[core != 0], minlength=count)
        label[candidates & (touched[groups] != 0)] = index


def _recover_receiver(h, s, v, chroma, label, colors):
    """Recover a support block visible only as narrow strips behind the top."""
    if colors[1] in ("dark_blue", "light_blue") and colors[0] not in COOL:
        support = ((h >= 91) & (h <= 114) & (s > 96) & (chroma > 62) & (v >= 87))
        # A thin sky-blue rim against a red top is desaturated by the
        # color transition. Do not include similarly tinted dark fingers.
        support |= (h >= 94) & (h <= 111) & (chroma >= 48) & (v > 155)
        vicinity = cv2.dilate((label == ALL_COLORS.index(colors[0]) + 1).astype(np.uint8),
                              np.ones((25, 25), np.uint8))
        n, cc, stats, _ = cv2.connectedComponentsWithStats(support.astype(np.uint8))
        touched = np.bincount(cc[vicinity > 0], minlength=n)
        use = (stats[:, 4] >= 7) & (touched >= 4)
        use &= (stats[:, 2] <= 68) & (stats[:, 3] <= 72)
        use[0] = False
        label[use[cc]] = ALL_COLORS.index(colors[1]) + 1
    if colors[0] == "light_blue" and colors[1] == "dark_blue":
        # Recover the final triangular sliver as the support moves behind
        # a fingertip. Ribs on the gripper are darker and less saturated.
        blue = (h >= 100) & (h <= 110) & (s >= 160) & (v >= 85) & (chroma >= 63)
        n, cc, stats, _ = cv2.connectedComponentsWithStats(blue.astype(np.uint8))
        keep = (stats[:, 4] >= 7) & (stats[:, 1] > 140) & (stats[:, 4] <= 90)
        keep[0] = False
        label[keep[cc] & (label == 0)] = 5
    if colors[1] not in ("yellow", "green"):
        return
    top = (label == ALL_COLORS.index(colors[0]) + 1).astype(np.uint8)
    if cv2.countNonZero(top) < 130:
        return
    # Restrict relaxed tests to the immediate neighborhood of a visible
    # block. A large solid seed cannot be required at the point of contact.
    nearby = cv2.dilate(top, np.ones((37, 37), np.uint8)) != 0
    if colors[1] == "yellow":
        candidate = ((h >= 19) & (h <= 34) & (chroma >= 35)) | (
            (h >= 16) & (h <= 29) & (s >= 105) & (chroma >= 43)
        ) | ((h >= 20) & (h <= 35) & (v >= 225) & (chroma >= 16))
        seed = ((h >= 20) & (h <= 31) & (chroma >= 43)) | (
            (h >= 17) & (h <= 28) & (s >= 115) & (chroma >= 50)
        ) | ((h >= 23) & (h <= 33) & (v >= 231) & (chroma >= 26))
    else:
        candidate = (h >= 69) & (h <= 91) & (chroma >= 31)
        seed = (h >= 73) & (h <= 89) & (s >= 66) & (chroma >= 42)
        if colors[0] == "light_blue":
            # A cyan highlight can mimic a green edge in sunlight.
            seed &= (s >= 102) & (chroma >= 46)
    paint = candidate
    candidate = candidate & nearby & ((label == 0) | (label == ALL_COLORS.index(colors[1])+1))
    n, group, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8))
    count = np.bincount(group[seed], minlength=n)
    keep = (stats[:, 4] >= 10) & (count >= 5)
    keep[0] = False
    label[keep[group]] = 1 + ALL_COLORS.index(colors[1])
    if colors[1] == "yellow":
        # Use proximity to identify a partially occluded yellow block, then
        # recover its whole connected face, including the far side of the grip.
        n, ids, stats, _ = cv2.connectedComponentsWithStats(paint.astype(np.uint8))
        visible = np.bincount(ids[keep[group]], minlength=n)
        face = (visible >= 10) & (stats[:, 2] <= 65) & (stats[:, 3] <= 70)
        face &= (stats[:, 4] >= 0.2 * stats[:, 2] * stats[:, 3])
        face[0] = False
        label[face[ids] & (label == 0)] = 2
        # The receiver sometimes enters through the bottom of the wrist
        # frame before the gripper moves over it. The visible patch can
        # be too narrow for erosion-based seeds.
        entering = (paint & (h >= 21) & (h <= 31) & (chroma >= 49) & (v >= 125))
        n, ids, stats, _ = cv2.connectedComponentsWithStats(entering.astype(np.uint8))
        y, w, height, area = stats[:, 1:].T
        side = (stats[:, 0] == 0) | (stats[:, 0] + w == len(h))
        compact = (y >= 120) & (area >= 160) & (area >= 0.40 * w * height)
        keep = ((y >= 155) | compact | (side & (y >= 65))) & (area >= 22)
        keep &= (w <= 55) & (height <= 60) & (area >= 0.12 * w * height)
        keep[0] = False
        label[keep[ids] & (label == 0)] = 2
        # Clipped paint retains just the warm channel imbalance while
        # the nearby sunlit tabletop is blue. Require a colored edge.
        highlight = (v >= 235) & (s <= 50) & (((h >= 18) & (h <= 40)) | (s <= 5))
        if np.count_nonzero(highlight) >= 65:
            n, ids, stats, _ = cv2.connectedComponentsWithStats(highlight.astype(np.uint8))
            near_yellow = cv2.dilate((label == 2).astype(np.uint8), np.ones((5, 5), np.uint8))
            touched = np.bincount(ids[near_yellow != 0], minlength=n)
            keep = (stats[:, 4] >= 65) & (stats[:, 2] < 64) & (stats[:, 3] < 68)
            keep &= (stats[:, 1] > 90) & (touched >= 30)
            keep[0] = False
            label[keep[ids] & (label == 0)] = 2
        # At contact the shaded baseline can be only one or two rows.
        touching = cv2.dilate(top, np.ones((9, 9), np.uint8)) != 0
        glimmer = (h >= 21) & (h <= 33) & (chroma >= 32) & (s >= 56) & touching
        n, ids, stats, _ = cv2.connectedComponentsWithStats(glimmer.astype(np.uint8))
        keep = (stats[:, 4] >= 8) & (stats[:, 2] >= 4) & (stats[:, 3] <= 9)
        keep[0] = False
        label[keep[ids] & (label == 0)] = 2
    if colors[0] == "light_blue" and colors[1] == "green":
        # At contact the light-blue component may engulf the small exposed
        # green triangle underneath it. Restore only a coherent green core.
        tip = (h >= 73) & (h <= 90) & (s >= 85) & (v > 70) & nearby
        tip[:175] = False
        n, ids, stats, _ = cv2.connectedComponentsWithStats(tip.astype(np.uint8))
        significant = stats[:, 4] >= 6
        significant[0] = False
        label[significant[ids]] = 3


def _red_receiver(rgb, label, colors, main):
    """A nearly occluded red support often has only a narrow rim left."""
    src = (label == ALL_COLORS.index(colors[0]) + 1).astype(np.uint8)
    if cv2.countNonZero(src) < (12 if main else 70):
        return
    # Use adjacency for selecting components, never for cutting a face.
    size = 17 if main else 47
    near = cv2.dilate(src, np.ones((size, size), np.uint8)) != 0
    r, g, b = cv2.split(rgb)
    rg = cv2.subtract(r, g)
    rb = cv2.subtract(r, b)
    warm = (rg >= 34) & (rb >= 18) & (r >= 65)
    if not main:
        # In warm light the table also has R > G > B. Actual red paint
        # has a magenta undertone or a much larger red-green separation.
        warm &= (cv2.subtract(g, b) <= 10) | (rg >= 63)
    strong = (rg >= 36) & (rb >= 24) & near & warm
    if not np.any(strong):
        return
    n, ids, stats, _ = cv2.connectedComponentsWithStats(warm.astype(np.uint8))
    support = np.bincount(ids[strong], minlength=n)
    keep = (support >= (3 if main else 6)) & (stats[:, 4] >= (4 if main else 9))
    keep &= (stats[:, 2] <= (18 if main else 70)) & (stats[:, 3] <= (20 if main else 70))
    keep[0] = False
    label[keep[ids] & (label == 0)] = 1


def _coherent_wrist_faces(label, h, s, v, chroma, colors):
    """Restore connected faces when glare obscures a normal color seed."""
    if "yellow" in colors[:2]:
        dark_top = np.mean(v[:94] < 79)
        window = dark_top > 0.18 and np.mean(v[:94] > 236) > 0.015
        if window and np.count_nonzero((v < 75).mean(axis=1) > 0.74) >= 12:
            # With full-width dark window bars, bright ochre texture in
            # the lower part of the frame belongs to foliage outside.
            return
        # In grazing light yellow ranges from ochre to near-white. The
        # exposed face must still have a compact, smooth patch of paint.
        gold = (h >= 18) & (h <= 33) & (v > 110) & (chroma >= 67)
        glint = (v >= 240) & (h >= 19) & (h <= 36) & (s >= 12)
        white = (v >= 247) & (s < 15)
        union = gold | glint | white
        solid = cv2.erode((gold | glint).astype(np.uint8), np.ones((4, 4), np.uint8))
        n, ids, stats, _ = cv2.connectedComponentsWithStats(union.astype(np.uint8))
        proof = np.bincount(ids[solid != 0], minlength=n)
        marked = np.bincount(ids[label == 2], minlength=n)
        lit = np.bincount(ids[gold & (h >= 20) & (v >= 185)], minlength=n)
        x, y, w, z, area = stats.T
        compact = (w <= 60) & (z <= 67) & (area >= 0.25 * w * z)
        accept = (proof >= 36) & ((lit >= 30) | (marked >= 12))
        # Confine white recovery to the lower half, away from the window.
        accept &= (y >= 113) | ((lit >= 55) & (proof >= 60))
        accept |= (lit >= 24) & (proof >= 18) & (y >= 115)
        # A saturated highlight can reduce the last unobscured triangle
        # to white, with a few yellow pixels bordering a dark fingertip.
        finger = cv2.dilate((v < 65).astype(np.uint8), np.ones((7, 7), np.uint8))
        contact = np.bincount(ids[glint & (finger != 0)], minlength=n)
        accept |= (y >= 140) & (proof >= 10) & (contact >= 7) & (area >= 60)
        # The bottom of the frame can already show a real block while
        # the top still sees the window or the other arm's lime bracket.
        if window:
            ochre = gold & (h <= 30) & (chroma >= 78)
            evidence = np.bincount(ids[ochre], minlength=n)
            accept &= (y >= 154) & (evidence >= 36) & (evidence > area * 0.25)
        elif dark_top > 0.18:
            accept &= y >= 68
        accept &= compact
        accept[0] = False
        label[accept[ids] & (label == 0)] = 2
    if colors[:2] == ("light_blue", "green"):
        # The cyan paint can shift toward green in direct sunlight. A
        # connected, overexposed cyan face remains a single object.
        cyan = (h >= 87) & (h <= 99) & (s >= 90) & (v >= 198)
        n, ids, stats, _ = cv2.connectedComponentsWithStats(cyan.astype(np.uint8))
        seed = np.bincount(ids[(v >= 239) & (h >= 91)], minlength=n)
        lit = (seed >= 80) & (stats[:, 4] >= 230)
        lit[0] = False
        label[lit[ids]] = 4
        # Black plastic on the table can meet the block's far side. Its
        # diffuse reflection is dim and much bluer than the illuminated face.
        plastic = (label == 4) & (h >= 102) & (s < 160) & (v < 153)
        plastic[138:204, 90:126] = False
        label[plastic] = 0


def segment_blocks(rgb, main, colors):
    """Return one mutually exclusive source label per pixel and a soft edge."""
    if rgb.shape != (224, 224, 3):
        raise ValueError("Recoloring is calibrated for 224x224 RGB training frames.")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    chroma = v - cv2.min(cv2.min(rgb[:, :, 0], rgb[:, :, 1]), rgb[:, :, 2])
    label = np.zeros(h.shape, np.uint8)
    alpha = np.zeros(h.shape, np.uint8)
    groups = []
    if "red" in colors:
        groups.append((("red",), ((h >= 163) | (h <= 4)) & (chroma >= 43),
                       ((h >= 166) | (h <= 3)) & (chroma >= 69)))
    if "yellow" in colors:
        yellow = (h >= 19) & (h <= 34) & (chroma >= 39)
        seed = (h >= 22) & (h <= 31) & (chroma >= 54)
        if not main:
            # A solid patch with low local texture distinguishes the painted
            # face from yellow-green foliage behind the window bars.
            smooth = cv2.absdiff(v, cv2.blur(v, (5, 5))) < 13
            seed = cv2.erode((seed & smooth).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            glint = (h >= 20) & (h <= 35) & (chroma >= 13) & (v >= 242)
            yellow = ((h >= 20) & (h <= 34) & (chroma >= 36)) | glint
            # Very bright yellow patches can be almost white in direct sun.
            seed |= cv2.erode(glint.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            yellow = cv2.morphologyEx(yellow.astype(np.uint8), cv2.MORPH_OPEN,
                                      np.ones((3, 3), np.uint8)).astype(bool)
            # A wrist initially facing the window sees alternating dark
            # mullions and bright foliage. Retain solid, saturated paint
            # on the table while excluding the upper window in that view.
            window = np.mean(v[:94] < 79) > 0.18 and np.mean(v[:94] > 236) > 0.015
        groups.append((("yellow",), yellow, seed))
    cool = [c for c in COOL if c in colors]
    if cool:
        # Separate saturated faces from blue reflections in the gripper and
        # anodized metal. Green blocks have lower chroma than the blue ones.
        blue = (h >= 72) & (h <= 117) & (chroma >= 39)
        seed = (h >= 76) & (h <= 109) & (chroma >= 73) & (s >= 111)
        if main:
            blue &= (s > 85) | (h < 100)
            blue &= (h < 103) | (s >= 125) | (chroma >= 85)
            seed &= (h < 102) | (chroma > 119) | ((h <= 105) & (s > 175))
            if "dark_blue" not in cool:
                seed &= h < 102
            if cool == ["green"]:
                seed &= h < 95
        else:
            seed &= (h < 94) | (chroma > 97)
            if colors[0] == "green":
                # The fingertip can shade most of the green face during
                # approach. The exposed part still has a saturated green hue.
                seed |= (h >= 75) & (h <= 87) & (s >= 150) & (chroma >= 51)
            blue &= (s > 112) | (chroma > 95)
            blue &= (h <= 100) | (s >= 145) | (chroma >= 88)
            blue &= (v > 80) | (s > 176)
            if "dark_blue" not in cool:
                seed &= h <= 101
                blue &= (h < 103) | (s > 168)
            if cool == ["green"]:
                seed &= h <= 93
                blue &= h <= 97
        groups.append((cool, blue, seed))
    for family, loose, core in groups:
        if main:
            loose[:65] = False
            loose[:, :49] = False
            loose[:, 206:] = False

        if not np.any(core & loose) and (main or family != ("yellow",)):
            continue
        n, components, stats, _ = cv2.connectedComponentsWithStats(loose.astype(np.uint8))
        strong = np.bincount(components[core], minlength=n)
        for k in range(1, n):
            x, y, w, z, area = stats[k]
            sliver = (not main and family == ("yellow",) and 82 < x+w/2 < 136
                      and y >= 140 and w <= 32 and z <= 16)
            # An entering support may only be a few pixels inside the frame.
            if not main and family == cool and y + z == len(h) and strong[k] >= 10:
                sliver = True
            if not sliver and (strong[k] < (3 if main else 14) or area < (9 if main else 35)):
                continue
            if w > (32 if main else 100) or z > (36 if main else 115):
                continue
            if family == ("yellow",):
                if sliver and area < 26:
                    continue
                if not main and not sliver and (area < 45 or area < w*z*0.24 or max(w,z) > 88):
                    continue
                if main and (min(w,z) < 3 or area < w*z*0.32):
                    continue
            if not main and area < 110 and (w < 4 or z < 4) and y+z < 224:
                continue
            roi = np.s_[y:y+z, x:x+w]
            mask = components[roi] == k
            if family == ("yellow",) and not main:
                held = 70 <= x+w/2 <= 143 and y+z/2 > 119 and z <= 74
                if window and (y < 123 or np.percentile(chroma[roi][mask], 90) < 76):
                    continue
                # The yellow-green gripper crosses the wrist view in front
                # of a very dark motor housing, sometimes at the frame edge.
                if np.mean(v[:94] < 79) > 0.58 and np.median(h[roi][mask]) >= 29:
                    continue
                if np.median(h[roi][mask]) >= (32 if held else 31):
                    continue
                if not held and (strong[k] < area * 0.065 or z > 73):
                    continue
                if not held and np.percentile(chroma[roi][mask], 90) < 69 and np.median(v[roi][mask]) < 250:
                    continue
                if not held and y < 100 and np.std(h[roi][mask]) > 3.8 and np.median(v[roi][mask]) < 200:
                    continue
                # Exclude the lime bracket on the other arm against dark metal.
                rim = v[max(0,y-6):y+z+6, max(0,x-6):x+w+6]
                above = v[max(0,y-32):y, max(0,x-10):x+w+10]
                if y < 120 and above.size and np.mean(above < 85) > 0.28:
                    continue
                sunlit = (area >= 200 and y >= 120 and np.median(v[roi][mask]) >= 238)
                if not held and not sunlit and np.mean(rim < 78) > 0.14 and np.median(h[roi][mask]) >= 30:
                    continue
                near = cv2.dilate((mask & core[roi]).astype(np.uint8), np.ones((19, 19), np.uint8))
                if not sliver:
                    mask &= (near != 0) | (chroma[roi] >= 55)
                elif np.median(chroma[roi][mask]) < 39:
                    continue
                if not held and y + z < len(h):
                    texture = cv2.absdiff(v[roi], cv2.blur(v[roi], (5, 5)))
                    # Blur at a dark occluding finger can perturb the whole
                    # patch. Only apply the texture veto to weak detections.
                    if not sunlit and np.mean(texture[mask]) > 8 and (strong[k] < area * 0.18 or y < 140):
                        continue
            if family == ("yellow",) and main:
                if np.median(h[roi][mask]) > 31 or w > 21 or z > 26:
                    continue
                # The fluorescent bracket has a yellow rim, but its adjacent
                # metal stripe is lime. Avoid accepting the rim on its own.
                if np.median(h[roi][mask]) >= 27:
                    margin = np.s_[max(0, y-3):y+z+3, max(0, x-3):x+w+3]
                    lime = (h[margin] >= 35) & (h[margin] <= 48) & (s[margin] >= 85)
                    paint = mask & (h[roi] >= 21) & (h[roi] <= 30) & (chroma[roi] >= 58)
                    if np.count_nonzero(lime) >= 9 and np.count_nonzero(paint) < max(7, area * 0.2):
                        continue
                # The bottom face of a stack is dimmer than the gripper
                # bracket, but has a compact footprint and more chroma.
                base = (colors[1] == "yellow" and w <= 10 and z <= 21
                        and np.max(chroma[roi][mask]) >= 72)
                if colors[0] == "yellow" and w <= 5 and np.median(v[roi][mask]) < 135:
                    continue
                # A small yellow label is recessed in the black motor body.
                # Reject this seed before tracking so its occasional detection
                # cannot be propagated through otherwise stationary frames.
                if colors[0] == "yellow" and w <= 9 and z <= 13 and np.max(v[roi][mask]) < 183:
                    margin = np.s_[max(y-2, 0):y+z+2, max(x-2, 0):x+w+2]
                    part = (components[margin] == k).astype(np.uint8)
                    ring = cv2.dilate(part, None, iterations=2) != part
                    if np.mean(v[margin][ring] < 99) >= 0.85:
                        continue
                if not base and (np.max(v[roi][mask]) < 151 or
                                 (np.median(v[roi][mask]) < 130 and np.max(chroma[roi][mask]) < 95)):
                    continue
            if family == cool and not main:
                # A high-saturation core can touch the gripper. Bound growth
                # into the dim fingers and strongly tinted reflections.
                trusted = mask & core[roi]
                near = cv2.dilate(trusted.astype(np.uint8), np.ones((13, 13), np.uint8))
                lit_green = (h[roi] >= 75) & (h[roi] <= 89) & (s[roi] >= 92) & (v[roi] >= 145)
                if "green" not in colors[2:]:
                    lit_green.fill(False)
                mask &= ((near != 0) & ((s[roi] >= 130) | (chroma[roi] > 97) | lit_green)) | (s[roi] > 175)
                # A bright sliver entering at the bottom edge has lower
                # saturation but still a strongly chromatic cyan core.
                entering = (colors[0] == "light_blue" and y + z == len(h)
                            and area >= 100 and strong[k] >= 75
                            and np.median(v[roi][components[roi] == k]) > 200)
                if not entering and np.median(s[roi][mask]) < 130:
                    continue
            if family == cool and main:
                if area > 260 or w > 24 or z > 30:
                    continue
                near = cv2.dilate((mask & core[roi]).astype(np.uint8), np.ones((9, 7), np.uint8))
                mask &= (near != 0) | (s[roi] > 165)
                if np.median(s[roi][mask]) < 105 or np.max(chroma[roi][mask]) < 82:
                    continue
                if np.median(h[roi][mask]) > 103 and np.max(chroma[roi][mask]) < 118:
                    continue
            if len(family) == 1:
                parts = [(family[0], mask)]
            else:
                parts = _cool_labels(h[roi], v[roi], chroma[roi], mask, family, main, colors[0])
            for color, part in parts:
                label[roi][part] = 1 + ALL_COLORS.index(color)
    if not main:
        _recover_receiver(h, s, v, chroma, label, colors)
        if "yellow" in colors[:2]:
            _coherent_wrist_faces(label, h, s, v, chroma, colors)
    _complete_faces(label, h, s, v, chroma, main, colors)
    if not main and colors[0] == "yellow":
        # A saturated highlight can span the entire top of a held block.
        # Connect it to the already identified face, even when the nearest
        # non-white seed is on the opposite side of the block.
        grip = np.s_[119:194, 84:133]
        face = label[grip]
        clipped = (v[grip] >= 238) & (s[grip] <= 53)
        if np.count_nonzero(clipped & (s[grip] <= 12)) >= 60:
            n, ids, stats, _ = cv2.connectedComponentsWithStats(clipped.astype(np.uint8))
            overlap = np.bincount(ids[face == 2], minlength=n)
            keep = (stats[:, 4] >= 240) & (overlap >= 90)
            keep &= (stats[:, 2] <= 43) & (stats[:, 3] <= 58)
            keep[0] = False
            face[keep[ids] & (face == 0)] = 2
    if colors[1] == "red":
        _red_receiver(rgb, label, colors, main)
    if not main and colors[:2] == ("light_blue", "green"):
        _coherent_wrist_faces(label, h, s, v, chroma, colors)
    alpha[label != 0] = 255
    # Feather only unassigned border pixels. A border shared between
    # different labels stays untouched instead of mixing the two colors.
    if label.any():
        border = cv2.dilate(label, np.ones((3, 3), np.uint8))
        low = cv2.erode(np.where(label == 0, 255, label).astype(np.uint8), np.ones((3, 3), np.uint8))
        edge = (label == 0) & (border == low) & (chroma >= 16)
        if not main:
            allowed = (border < 3) | (h < 103) | (v > 80)
            if colors[0] == "light_blue":
                allowed[138:190, 97:122] = True
            edge &= allowed
        label[edge] = border[edge]
        alpha[edge] = 92
        # Remove the source hue from antialiased outlines too. Blending back
        # the original RGB here would reintroduce a bright cyan rim.
        tinted = ((border >= 3) & (h >= 66) & (h <= 120)) | (
            (border == 1) & ((h >= 157) | (h <= 8))
        ) | ((border == 2) & (h >= 18) & (h <= 36))
        alpha[edge & tinted] = 255
        if not main and set(colors[:2]) != {"light_blue", "dark_blue"}:
            # Demarcate a one-pixel inter-block seam only when the two
            # paints are directly opposite. Preserve unbounded background.
            gap = (label == 0) & (border != low) & (border > 0) & (low < 255)
            gap &= (chroma >= 16) & (v >= 65)
            ys, xs = np.where(gap[1:-1, 1:-1])
            ys, xs = ys + 1, xs + 1
            if ys.size:
                hi, lo = border[ys, xs], low[ys, xs]
                across = np.zeros_like(hi, dtype=bool)
                for dy, dx in ((1, 0), (0, 1), (1, 1), (1, -1)):
                    left = label[ys-dy, xs-dx]
                    right = label[ys+dy, xs+dx]
                    across |= ((left == lo) & (right == hi)) | ((left == hi) & (right == lo))
                hues = np.array([0] + [PROFILES["wrist"][c][0] for c in ALL_COLORS])
                h0 = h[ys, xs].astype(np.int16)
                d1 = np.abs((h0 - hues[lo] + 90) % 180 - 90)
                d2 = np.abs((h0 - hues[hi] + 90) % 180 - 90)
                choose = np.where(d1 < d2, lo, hi)
                label[ys[across], xs[across]] = choose[across]
                alpha[ys[across], xs[across]] = 255
    if not main and colors[0] == "yellow":
        # Exclude low-saturation wood grain above a lit top. Its hue is
        # slightly warmer than yellow paint and it lacks a nearby core.
        strong = (label == 2) & (h >= 21) & (h <= 35) & (chroma >= 44)
        strong |= (label == 2) & (v >= 229)
        near = cv2.dilate(strong.astype(np.uint8), np.ones((5, 5), np.uint8))
        grain = (label == 2) & (near == 0) & (h <= 20) & (chroma <= 44) & (v >= 145)
        label[grain] = 0
        alpha[grain] = 0
    if not main and colors[:2] == ("light_blue", "green"):
        # A bright cyan edge may meet the green receiver. Keep the
        # antialiasing on each lit row attached to its own face.
        lit = (label == 4) & (h >= 91) & (h <= 100) & (v > 231) & (s > 150)
        rim = cv2.dilate(lit.astype(np.uint8), np.ones((1, 7), np.uint8))
        label[(label == 3) & (rim != 0) & (h >= 85) & (v >= 165)] = 4
    if not main and colors[1] == "yellow":
        # A short run of warm wood grain can join the shaded yellow side.
        # Trim low-chroma horizontal spurs beyond the two-pixel paint rim.
        bright = (label == 2) & (h >= 21) & (h <= 34) & ((chroma >= 44) | (v > 221))
        weak = (label == 2) & (h <= 19) & (chroma <= 41) & (v >= 150) & (v <= 205)
        if np.any(weak):
            outer = cv2.dilate(bright.astype(np.uint8), np.ones((3, 15), np.uint8))
            inner = cv2.dilate(bright.astype(np.uint8), np.ones((5, 5), np.uint8))
            fringe = weak & (outer != 0) & (inner == 0)
            count, ids, stats, _ = cv2.connectedComponentsWithStats(fringe.astype(np.uint8))
            trim = (stats[:, 2] >= 3) & (stats[:, 4] >= 12)
            trim[0] = False
            halo = cv2.dilate(trim[ids].astype(np.uint8), np.ones((3, 3), np.uint8))
            spur = (halo != 0) & (label == 2) & (chroma <= 43) & (h <= 20)
            label[spur] = 0
            alpha[spur] = 0
    if main and colors[0] == "yellow":
        # Nearly white tops between the fingers can have no saturated core.
        # Require a compact warm highlight and a nearby occluding finger.
        glint = (h >= 21) & (h <= 39) & (v >= 208) & (chroma >= 16)
        glint[:65] = glint[:, :49] = glint[:, 206:] = False
        n, ids, stats, _ = cv2.connectedComponentsWithStats(glint.astype(np.uint8))
        if n > 1:
            finger = cv2.dilate((v <= 75).astype(np.uint8), None, iterations=5)
            lime = cv2.dilate(((h >= 36) & (h <= 49) & (s >= 87)).astype(np.uint8),
                              None, iterations=2)
            lit = np.bincount(ids[(h <= 35) & (chroma >= 28)], minlength=n)
            touch = np.bincount(ids[finger != 0], minlength=n)
            hardware = np.bincount(ids[lime != 0], minlength=n)
            x, y, w, z, area = stats.T
            compact = (w >= 4) & (w <= 14) & (z <= 16) & (area >= 16)
            compact &= (area >= 0.4*w*z) & (lit >= 9) & (touch >= 8) & (hardware < area * 0.3)
            compact[0] = False
            recover = compact[ids] & (label == 0)
            label[recover] = 2
            alpha[recover] = 255
    if main and colors[1] == "yellow":
        # A yellow base can merge with its warm shadow on the table. Keep
        # one antialiased row below the last distinctly painted cross-section.
        count, ids, stats, _ = cv2.connectedComponentsWithStats((label == 2).astype(np.uint8))
        for k in range(1, count):
            x, y, w, z, _ = stats[k]
            if z < 21 or w > 15:
                continue
            roi = np.s_[y:y+z, x:x+w]
            block = ids[roi] == k
            paint = (chroma[roi] >= 55) & (h[roi] >= 17) & (h[roi] <= 33)
            rows = np.flatnonzero((block & paint).sum(axis=1) >= 2)
            if len(rows) < 8:
                continue
            shadow = block & (chroma[roi] < 51)
            shadow[:rows[-1]+2] = False
            label[roi][shadow] = 0
            alpha[roi][shadow] = 0
    if not main and colors[0] == "dark_blue":
        # The bluish finger ribs run along the outer sides of the grasp.
        # At close range the paint has much higher saturation than these ribs.
        rib = (label == 5) & (h >= 101) & (s < 150) & (v < 160)
        rib[:130] = False
        rib[:, 83:140] = False
        label[rib] = 0
        alpha[rib] = 0
    return hsv, label, alpha


def _sequence(frames, main, colors):
    """Resolve transient dropouts with agreeing neighbors and current chroma."""
    it = (segment_blocks(im, main, colors) for im in frames)
    # In the static camera the support block stays in place. Reject small
    # yellow reflections from the moving bracket outside its initial footprint.
    support = None
    if main and colors[1] == "yellow":
        _, initial, _ = segment_blocks(frames[0], main, colors)
        n, ids, stats, _ = cv2.connectedComponentsWithStats((initial == 2).astype(np.uint8))
        if n > 1:
            k = 1 + np.argmax(stats[1:, 4])
            if stats[k, 4] >= 55:
                support = cv2.dilate((ids == k).astype(np.uint8), np.ones((29, 29), np.uint8))
                base = cv2.dilate((ids == k).astype(np.uint8), np.ones((5, 11), np.uint8))
                bottom = stats[k, 1] + stats[k, 3]
    past = None
    current = next(it, None)
    while current is not None:
        future = next(it, None)
        hsv, label, alpha = current
        if past is not None and future is not None:
            # Require actual color evidence at t. Do not drag the previous
            # mask across the background when the arm moves or occludes it.
            agree = (past == future[1]) & (past != 0) & (past != label) & (future[2] == 255)
            if agree.any():
                channels = hsv[agree]
                owner = past[agree]
                hue = channels[:, 0].astype(np.int16)
                hue[hue > 155] -= 180
                chroma = channels[:, 1].astype(np.float32) * channels[:, 2] / 255
                match = np.where(owner == 1, np.abs(hue + 4) < 13,
                                 np.where(owner == 2, (hue >= 20) & (hue <= 34),
                                          (hue >= 75) & (hue <= 114)))
                match &= chroma > np.where(owner == 2, 22, 45)
                indices = np.flatnonzero(agree)[match]
                label.flat[indices] = owner[match]
                alpha.flat[indices] = 255
        if support is not None:
            # In a stack only a very small dim patch can remain exposed.
            # Use the initial base's lower edge to cut off the long shadow.
            h, s, v = cv2.split(hsv)
            c = cv2.multiply(s, v, scale=1 / 255, dtype=cv2.CV_8U)
            source = (label == 1 + ALL_COLORS.index(colors[0])).astype(np.uint8)
            adjacent = cv2.dilate(source, np.ones((15, 15), np.uint8))
            paint = (h >= 19) & (h <= 34) & (c >= 36)
            paint &= (base != 0) & (adjacent != 0) & (label == 0)
            if np.count_nonzero(paint & (c >= 51)) >= 3:
                label[paint] = 2
                alpha[paint] = 255
            outside = (label == 2) & (support == 0)
            outside[bottom:] |= (label[bottom:] == 2) & (c[bottom:] < 54)
            label[outside] = 0
            alpha[outside] = 0
        yield hsv, label, alpha
        past, current = label, future


def _recover_main_grasp(sequence, frames, source, gripper):
    """Look for exposed paint in the moving gripper, including above the desk.

    The fixed table detector intentionally avoids the windows. While carrying
    a block, use change from the initial view, nearby dark fingers and compact
    color evidence to separate the moving face from those reflections.
    """
    color = ALL_COLORS.index(source) + 1
    background = np.median(frames[:5], axis=0).astype(np.uint8)
    closed = np.asarray(gripper) < 210
    # Include pickup and release transitions, but not the return to rest.
    carrying = np.zeros(len(closed), bool)
    changes = np.diff(np.r_[False, closed, False].astype(np.int8))
    for start, stop in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
        if stop - start >= 18 and stop < len(closed):
            carrying[max(0, start-8):stop+9] = True
    for t, (hsv, label, alpha) in enumerate(sequence):
        if t == 0:
            pickup_zone = cv2.dilate((label == color).astype(np.uint8), None, iterations=6)
        if not carrying[t] and source not in ("green", "dark_blue"):
            yield hsv, label, alpha
            continue
        h, s, v = cv2.split(hsv)
        c = cv2.multiply(s, v, scale=1 / 255, dtype=cv2.CV_8U)
        if source == "yellow":
            loose = (h >= 21) & (h <= 39) & (c >= 26) & (v >= 80)
            loose |= (v >= 220) & (h >= 19) & (h <= 43) & (c >= 11)
            strong = (h >= 23) & (h <= 35) & (c >= 43) & (v >= 124)
            strong |= (h >= 24) & (h <= 39) & (v >= 238) & (c >= 16)
        elif source == "green":
            loose = (h >= 71) & (h <= 94) & (c >= 27) & (s >= 77) & (v >= 56)
            strong = (h >= 75) & (h <= 92) & (c >= 40) & (s >= 110)
            # A dim side can be all that remains visible in a failed pickup.
            shaded = (h >= 76) & (h <= 89) & (c >= 22) & (s >= 65) & (v >= 68) & (v <= 114)
            loose |= shaded
            strong |= shaded & (s >= 81)
        elif source == "light_blue":
            loose = (h >= 90) & (h <= 105) & (c >= 40) & (s >= 54) & (v >= 91)
            strong = (h >= 92) & (h <= 100) & (c >= 79) & (v >= 137)
            # Split the very bright moving face from a same-hue rail.
            hot = (v >= 240) & (h >= 91) & (h <= 100) & (s >= 82)
            loose &= (cv2.dilate(hot.astype(np.uint8), None) != 0) | (s >= 129)
            strong |= hot
        else:
            loose = (h >= 96) & (h <= 116) & (c >= 46) & (s >= 72) & (v >= 69)
            strong = ((h >= 99) & (h <= 112) & (c >= 74) & (s >= 145)) | (
                (h >= 97) & (h <= 105) & (v >= 230) & (s >= 93))
            strong |= (h >= 106) & (h <= 114) & (s >= 157) & (v >= 106)
        loose[:26] = loose[:, :42] = loose[:, 206:] = False
        changed = ~cv2.inRange(cv2.absdiff(background, frames[t]), (0, 0, 0), (17, 17, 17))
        if source == "dark_blue" and not carrying[t]:
            loose &= pickup_zone != 0
        else:
            loose &= changed != 0
        if not (strong & loose & (label == 0)).any():
            yield hsv, label, alpha
            continue
        n, cc, stats, _ = cv2.connectedComponentsWithStats(loose.astype(np.uint8))
        near = cv2.dilate((v <= 79).astype(np.uint8), None, iterations=5)
        good = np.bincount(cc[strong], minlength=n)
        fingers = np.bincount(cc[(near != 0) & (changed != 0)], minlength=n)
        x, y, w, z, size = stats.T
        use = (w <= 19) & (z <= 28) & (size >= 9) & (w >= 3) & (z >= 3)
        use &= (size >= 0.24 * w * z) & (good >= 4) & (fingers >= 5)
        use[0] = False
        for k in np.flatnonzero(use):
            roi = np.s_[y[k]:y[k]+z[k], x[k]:x[k]+w[k]]
            part = cc[roi] == k
            lab = label[roi]
            if source in ("light_blue", "dark_blue") and y[k] < 65:
                # Window rails share the hue but lack the saturated paint,
                # or the almost clipped color of a sunlit face.
                vivid = (s[roi] >= 141) & (c[roi] >= 95)
                vivid |= (v[roi] >= 243) & (h[roi] <= 100) & (s[roi] >= 85)
                if np.count_nonzero(part & vivid) < 7 or h[roi][part].mean() > 104:
                    continue
            if source == "light_blue" and y[k] >= 65:
                # Most stationary pale blue regions are already handled by
                # the calibrated table detector, including blue metal edges.
                continue
            if source == "yellow":
                # Reject the lime gripper, dark motor label and desk grain.
                margin = np.s_[y[k]-2:y[k]+z[k]+2, x[k]-2:x[k]+w[k]+2]
                lime = (h[margin] >= 36) & (h[margin] <= 48) & (s[margin] >= 85)
                if np.count_nonzero(lime) > 5 or np.median(v[roi][part]) < 152:
                    continue
                if np.percentile(v[roi][part], 85) < 191:
                    continue
                if np.median(h[roi][part]) > 35:
                    continue
                if y[k] >= 78 and np.median(h[roi][part]) < 24:
                    continue
            elif source == "dark_blue":
                if np.median(s[roi][part]) < 145 and np.median(v[roi][part]) < 220:
                    continue
                if not carrying[t] and np.count_nonzero(part & (s[roi] >= 156)) < 4:
                    continue
            if source == "green" and not carrying[t] and size[k] < 15:
                continue
            new = part & (lab == 0)
            lab[new] = color
            alpha[roi][new] = 255
        yield hsv, label, alpha


def _bridge_main_faces(sequence, frames, source):
    """Bridge short gaps in a source face using local matches in the camera.

    A patch can disappear as a whole when the last saturated seed becomes
    occluded. Require a coherent face in the current image and nearby RGB
    matches to an already observed face. Neither direction can cross a gap
    in visibility, and propagated pixels expire after a short hold.
    """
    masks = list(sequence)
    color = ALL_COLORS.index(source) + 1
    roi = np.s_[65:, 49:206]
    candidates = []
    for hsv, _, _ in masks:
        h, s, v = cv2.split(hsv[roi])
        c = cv2.multiply(s, v, scale=1 / 255, dtype=cv2.CV_8U)
        if source == "yellow":
            face = (h >= 20) & (h <= 34) & (c >= 37) & (v >= 86)
            face |= (v >= 212) & (h >= 20) & (h <= 37) & (c >= 27)
            lime = (h >= 36) & (h <= 48) & (s >= 81) & (v > 105)
            bracket = cv2.dilate(lime.astype(np.uint8), np.ones((5, 5), np.uint8))
            face &= (bracket == 0) | ((h < 30) & (c > 65))
        elif source == "green":
            face = (h >= 74) & (h <= 94) & (s >= 92) & (c >= 48)
        elif source == "light_blue":
            face = (h >= 90) & (h <= 101) & (c >= 54) & (v >= 102)
        else:
            face = (h >= 98) & (h <= 111) & (c >= 72) & (s >= 105)
        candidates.append(face)
    shifts = np.arange(-2, 3)
    dy, dx = np.meshgrid(shifts, shifts)
    for order in (range(len(masks)), reversed(range(len(masks)))):
        age = np.full(candidates[0].shape, 255, np.uint8)
        for t in order:
            _, lab, alpha = masks[t]
            label = lab[roi]
            frame = frames[t][roi]
            observed = (label == color) & (alpha[roi] == 255)
            pending = candidates[t] & (label == 0)
            if pending.any() and age.min() < 18:
                near = cv2.erode(age, None, iterations=2)
                y, x = np.nonzero(pending & (near < 18))
                if len(y) >= 3:
                    ny = (y[:, None] + dy.ravel()).clip(0, age.shape[0]-1)
                    nx = (x[:, None] + dx.ravel()).clip(0, age.shape[1]-1)
                    diff = np.abs(previous[ny, nx].astype(np.int16) - frame[y, x][:, None])
                    matched = ((age[ny, nx] < 18) & (diff.max(axis=2) < 30)).any(axis=1)
                    valid = np.zeros_like(age)
                    valid[y[matched], x[matched]] = 1
                    count = cv2.boxFilter(valid, -1, (5, 5), normalize=False)
                    keep = (valid != 0) & (count >= 3)
                    label[keep] = color
                    alpha[roi][keep] = 255
            previous = frame
            age = cv2.add(age, 1)
            if (label == color).any():
                age = cv2.erode(age, None, iterations=2)
            age[label != color] = 255
            age[observed] = 0
    yield from masks


def _anchor_main_receiver(sequence, colors, gripper):
    """Respect the fixed position of the lower block in the table view."""
    masks = list(sequence)
    base = ALL_COLORS.index(colors[1]) + 1
    initial = np.mean([lab == base for _, lab, _ in masks[:12]], axis=0) > 0.4
    n, ids, stats, _ = cv2.connectedComponentsWithStats(initial.astype(np.uint8))
    if n <= 1:
        yield from masks
        return
    k = 1 + np.argmax(stats[1:, 4])
    footprint = cv2.dilate((ids == k).astype(np.uint8), None, iterations=4)
    # A reset may close the empty fingers again at the end. Select an
    # actual release after a sustained grasp, never the final closed frame.
    closed = np.asarray(gripper) < 180
    changes = np.diff(np.r_[False, closed, False].astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    releases = stops[(stops - starts > 40) & (stops < len(masks))]
    released = int(releases[-1]) if releases.size else len(masks)
    source = ALL_COLORS.index(colors[0]) + 1
    for t, (hsv, lab, alpha) in enumerate(masks):
        if colors[1] == "yellow":
            # Exclude the similarly colored moving arm hardware even if
            # successive weak detections have propagated outside the base.
            clear = (lab == base) & (footprint == 0)
            lab[clear] = alpha[clear] = 0
        else:
            # A green upper block and blue lower block may become a single
            # component. Keep its visibly blue pixels with the receiver.
            h, s, v = cv2.split(hsv)
            blue = (lab == 3) & (footprint != 0) & (h >= 96) & (s > 100) & (v > 64)
            lab[blue] = base
            if t > released:
                # Shadow under the stack lowers the saturation of the blue
                # support. Require both the observed base location and the
                # current upper block, after the fingers have opened.
                top = cv2.dilate((lab == source).astype(np.uint8), None, iterations=10)
                c = cv2.multiply(s, v, scale=1 / 255, dtype=cv2.CV_8U)
                shaded = (footprint != 0) & (top != 0) & (h >= 95) & (h <= 119)
                shaded &= (v >= 60) & (c >= 25) & ((lab == 0) | (lab == base))
                lab[shaded] = base
                alpha[shaded] = 255
        yield hsv, lab, alpha


def _released_blue(hsv, active, light):
    """Fit the lit rectangular face as the fingers open and the wrist moves."""
    h, _, v = cv2.split(hsv)
    if light:
        top = (h <= 99) & (v >= 195)
    else:
        top = (h >= 100) & (v >= 139)
    top = cv2.morphologyEx((top & active).astype(np.uint8), cv2.MORPH_OPEN,
                           np.ones((5, 5), np.uint8))
    n, ids, stats, _ = cv2.connectedComponentsWithStats(top)
    if n <= 1:
        return active
    k = 1 + np.argmax(stats[1:, 4])
    if stats[k, 4] < 100:
        return active
    pts = cv2.findNonZero((ids == k).astype(np.uint8))
    box = cv2.minAreaRect(pts)
    shape = np.zeros_like(top)
    cv2.fillConvexPoly(shape, np.int32(np.rint(cv2.boxPoints(box))), 1)
    shape = cv2.dilate(shape, np.ones((3, 3), np.uint8))
    extra = active & (shape == 0)
    if not light:
        # A sunlit cyan tip can project inside the rounded top corners.
        highlight = (h <= 99) & (v >= 223) & active
        rim = cv2.dilate(highlight.astype(np.uint8), np.ones((3, 3), np.uint8))
        extra |= (rim != 0) & (h <= 100) & active
    n, edges, areas, _ = cv2.connectedComponentsWithStats(extra.astype(np.uint8))
    keep = (areas[:, 4] > 6)
    keep[0] = False
    return active & ~keep[edges]


def _track_blue_approach(masks, template, src):
    """Give an approaching blue block one identity through shade and glare."""
    previous = np.zeros_like(template, np.int32)
    tracks = [[]]
    for t, (hsv, lab, _) in enumerate(masks):
        n, ids, stats, _ = cv2.connectedComponentsWithStats((lab != 0).astype(np.uint8))
        current = np.zeros_like(previous)
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            roi = np.s_[y:y+h, x:x+w]
            part = ids[roi] == k
            overlap = np.bincount(previous[roi][part])
            overlap[0] = 0
            track = int(overlap.argmax())
            if overlap[track] < 0.18 * area:
                track = len(tracks)
                tracks.append([])
            current[roi][part] = track
            lit = part & (hsv[roi][:, :, 2] > 130)
            hue = np.median(hsv[roi][:, :, 0][lit if lit.any() else part])
            anchor = t >= len(masks)-5 and np.count_nonzero(part & template[roi]) > 180
            tracks[track].append((hue, area, anchor, lab[roi], part))
        previous = current
    for track in tracks[1:]:
        # Weight the decision toward unobscured observations and use the
        # closed fingers to identify the transported block unambiguously.
        vote = sum(area * np.clip(100 - hue, -3, 3) for hue, area, *_ in track)
        color = src if any(point[2] for point in track) else (4 if vote > 0 else 5)
        for _, _, _, lab, part in track:
            lab[part] = color


def _separate_blue_pair(sequence, main, colors, gripper):
    """Keep two overlapping blue objects distinct through physical contact.

    In the fixed camera the lower block is stationary before contact. In
    the wrist view the opposite is true: after closure the transported
    block is stationary between the fingertips. Estimate both silhouettes
    from the individual demonstration instead of relying on absolute hue
    thresholds for separating cyan shadows from dark-blue paint.
    """
    masks = list(sequence)
    src, target = (1 + ALL_COLORS.index(c) for c in colors[:2])
    closed = gripper < 180
    starts = np.flatnonzero(closed[1:] & ~closed[:-1]) + 1
    ends = np.flatnonzero(~closed[1:] & closed[:-1]) + 1
    holds = [(start, end) for start in starts for end in ends
             if end > start + 40 and closed[start:end].all()]
    if not holds:
        yield from masks
        return
    start, end = max(holds, key=lambda p: p[1] - p[0])
    if main:
        # These clips have a single stationary support block on the table.
        # Estimate its footprint before the robot approaches the stack.
        initial = np.mean([lab == target for _, lab, _ in masks[:12]], axis=0) > 0.4
        n, ids, stats, _ = cv2.connectedComponentsWithStats(initial.astype(np.uint8))
        if n <= 1:
            yield from masks
            return
        k = 1 + np.argmax(stats[1:, 4])
        footprint = cv2.dilate((ids == k).astype(np.uint8), np.ones((5, 5), np.uint8))
        x, y, w, z, _ = stats[k]
        reference = np.median([hsv for hsv, _, _ in masks[:12]], axis=0).astype(np.uint8)
        for i, (hsv, lab, alpha) in enumerate(masks):
            active = lab != 0
            bottom = active & (footprint != 0)
            # A contiguous component above the anchor can cover the base.
            # Once the top is in place only the lower edge of the base is visible.
            near = active[max(y-14, 0):y+z+2, max(x-3, 0):x+w+3]
            occupied = np.where(near.sum(axis=1) >= 3)[0]
            if i > start and occupied.size:
                first = occupied[0] + y - 14
                if i >= end - 25 or first < y-2:
                    cut = max(first + 14, y+z-5 if i >= end-25 else y-2)
                    bottom[:cut] = False
            # The source can pass in front of the fixed support before
            # contact. Only the visible support hue belongs to the base.
            hue, sat, val = cv2.split(hsv)
            if start < i < end - 21:
                clear = (val >= 145) & (sat >= 125)
                source_hue = hue >= 103 if colors[0] == "dark_blue" else hue <= 99
                # A shaded receiver has a similar hue to the transported
                # face. Keep pixels matching the unoccluded first frames.
                dh, ds, dv = cv2.split(cv2.absdiff(reference, hsv))
                stationary = (dh <= 4) & (ds <= 48) & (dv <= 40)
                top_core = (clear & source_hue & active & ~stationary).astype(np.uint8)
                top_side = cv2.dilate(top_core, None, iterations=3)
                bottom[(top_side != 0) & ~stationary] = False
            lab[active] = src
            lab[bottom] = target
            yield hsv, lab, alpha
    else:
        # A median over the first few held frames removes the moving receiver.
        # Estimate the silhouette from pixels persistent over most of transport.
        held = [lab != 0 for _, lab, _ in masks[start+6:end-10]]
        persistent = np.mean(held, axis=0) >= 0.77
        n, ids, stats, _ = cv2.connectedComponentsWithStats(persistent.astype(np.uint8))
        if n <= 1:
            yield from masks
            return
        k = 1 + np.argmax(stats[1:, 4])
        template = ids == k
        x, y, w, z, _ = stats[k]
        rim = cv2.dilate(template.astype(np.uint8), np.ones((1, 3), np.uint8))
        top = np.s_[max(0, y-2):y+1, x:x+w]
        # The grip is still closing for several frames after the encoder
        # threshold. Track whole blocks until the held silhouette has settled.
        settled = start + 18
        _track_blue_approach(masks[:settled], template, src)
        for i, (hsv, lab, alpha) in enumerate(masks):
            active = lab != 0
            if settled <= i < end-5:
                # Preserve sub-pixel motion of the edges while assigning the
                # receiver all non-overlapping blue areas.
                lab[active] = target
                lab[active & (rim != 0)] = src
                if i < end - 25:
                    # The transported face can move a few pixels in the grip.
                    # Do not turn a bright, unambiguously colored corner into
                    # a receiver simply because it is outside the template.
                    hue, sat, val = cv2.split(hsv)
                    strong = (sat >= 149) & (val >= 137)
                    source_hue = hue >= 101 if colors[0] == "dark_blue" else hue <= 98
                    near = cv2.dilate(rim, None, iterations=6)
                    exposed = active & (near != 0) & strong & source_hue
                    own = cv2.dilate(exposed.astype(np.uint8), None, iterations=3)
                    lab[active & (own != 0)] = src
                same_hue = hsv[top][..., 0] >= 100 if colors[0] == "dark_blue" else hsv[top][..., 0] < 100
                lab[top][active[top] & same_hue] = src
                if colors[0] == "dark_blue":
                    # Use the same bright cyan evidence on both sides of
                    # release. The lower block may already enter the wrist
                    # template while the fingertips are still closed.
                    hue, saturation, value = cv2.split(hsv)
                    cyan = active & (hue <= 99) & (value >= 223)
                    rim_cyan = cv2.dilate(cyan.astype(np.uint8), None)
                    # Contact changes the hue of a dark blue edge by a
                    # unit or two. Its saturation stays high even when the
                    # adjacent cyan face is blown out. Retain that edge.
                    dark_edge = (hue >= 100) & (saturation >= 205) & (value < 237)
                    lab[active & (rim_cyan != 0) & (hue <= 100) & ~dark_edge] = target
            elif end-5 <= i < end+48:
                source = _released_blue(hsv, active, colors[0] == "light_blue")
                lab[active] = target
                lab[source] = src
            yield hsv, lab, alpha


def _blend_yellow_rim(rgb, face):
    """Recover a one-pixel mixed highlight between the table and the top face."""
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    warm = (red >= 128) & (red <= 208) & (red >= green) & (red - green <= 16)
    warm &= (green - blue >= 25) & (red - blue <= 63) & ((face == 0) | (face == 2))
    lit = (face == 2) & (red >= 185) & (green >= 177) & (green - blue >= 28)
    # A slanted side can span many such rows. Only blend its outer rim.
    y, x = np.nonzero(warm[3:-1] & lit[4:] & ~lit[2:-2])
    if not len(y):
        return
    y += 3
    table = (rgb[y-3, x].astype(np.float32) + rgb[y-2, x]) * 0.5
    pixel = rgb[y, x].astype(np.float32)
    block = rgb[y+1, x].astype(np.float32)
    # Require both a rise in luminance and yellow chroma over the local wood.
    # This excludes yellowish grain, gripper shadows and flat specular regions.
    wood_chroma = table[:, 1] - table[:, 2]
    extra = pixel[:, 1] - pixel[:, 2] - wood_chroma
    rise = pixel[:, 1] - table[:, 1]
    valid = (table[:, 0] > 105) & (table[:, 0] < 210) & (extra >= 7) & (rise > 2)
    valid &= (block[:, 0] - table[:, 0] >= 30) & (block[:, 1] - pixel[:, 1] >= 9)
    if not valid.any():
        return
    contrast = block[:, 1] - table[:, 1] + block[:, 1] - block[:, 2] - wood_chroma
    fraction = np.clip((rise + extra) / np.maximum(contrast, 32), 0.0, 0.24)
    # Blend the calibrated wrist red into the table only in the mixed row.
    red_face = block[:, :1] * np.array([0.84, 0.35, 0.42], np.float32)
    rim = table + (red_face - table) * fraction[:, None]
    rgb[y[valid], x[valid]] = np.rint(rim[valid])
    face[y[valid], x[valid]] = 0


def _trim_yellow_top(rgb, owner):
    """Use native luminance to stop a held yellow top at the tabletop edge."""
    # Working after projection avoids smearing an abrupt jump across two
    # scanlines. Only suppress wood-colored pixels just above or alongside
    # a bright face. Keep darker pixels underneath it for contact shading.
    roi = np.s_[58:124, 76:144]
    red, green, blue = cv2.split(rgb[roi])
    face = owner[roi]
    bright = (face == 2) & (red >= 211) & (green >= 192)
    wood = (face == 2) & (red >= 120) & (red <= 207)
    wood &= (red >= green) & (cv2.subtract(red, blue) <= 54)
    if not wood.any() or np.count_nonzero(bright) < 80:
        return
    core = bright.astype(np.uint8)
    below = cv2.dilate(core, np.ones((6, 11), np.uint8), anchor=(5, 0))
    above = cv2.dilate(core, np.ones((6, 1), np.uint8), anchor=(0, 5))
    # Preserve shaded yellow on a tilted block, identified by a continuous
    # run of yellow in the current view rather than just one bright row.
    side = (face == 2) & (cv2.subtract(green, blue) >= 28) & (cv2.subtract(red, green) <= 12)
    side &= (red >= 157) & (red <= 210)
    side = cv2.morphologyEx(side.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    side = cv2.dilate(side, None)
    face[wood & (below != 0) & (above == 0) & (side == 0)] = 0
    _blend_yellow_rim(rgb[roi], face)


def _stable_color_edits(original, painted):
    """Diffuse only the color correction along local, source-matched tracks.

    An edge joins the same native pixel in two successive frames. Edges
    vanish at occlusions and strong motion. No original RGB is resampled,
    and independent time windows read the same unfiltered input.
    """
    n, h, w = original.shape[:3]
    if n < 2:
        return

    def close_pairs(rgb, distance):
        pixels = rgb.reshape(-1, w, 3)
        change = cv2.absdiff(pixels[h:], pixels[:-h])
        return cv2.inRange(change, (0, 0, 0), (distance,) * 3)

    # Work only in short neighborhoods of mask flicker, not over every
    # table pixel or over smooth illumination changes inside a painted face.
    flicker = close_pairs(original, 18) & ~close_pairs(painted, 22)
    hits = np.flatnonzero(flicker)
    if not len(hits):
        return
    area = h * w
    active = np.zeros(n * area, bool)
    for lag in range(-4, 6):
        idx = hits + lag * area
        active[idx[(idx >= 0) & (idx < active.size)]] = True
    pos = np.flatnonzero(active)
    time, pixel = np.divmod(pos, area)
    y, x = np.divmod(pixel, w)
    index = time, y, x
    raw = original[index].astype(np.float32)
    delta = painted[index].astype(np.float32) - raw
    # The sparse rows are sorted by time. Gather each available temporal
    # edge exactly once; never join different image locations.
    linked = active[:-area] & active[area:]
    left = np.flatnonzero(linked[pos[time < n - 1]])
    right = np.flatnonzero(linked[pos[time > 0] - area]) + np.count_nonzero(time == 0)
    difference = np.abs(raw[right] - raw[left]).max(axis=1)
    strength = np.clip((19 - difference) / 10, 0, 1)
    back = np.zeros(len(pos), np.int32)
    ahead = np.zeros_like(back)
    back[right] = left
    ahead[left] = right
    a = np.zeros((len(pos), 1), np.float32)
    b = np.zeros_like(a)
    a[right, 0] = strength * 0.39
    b[left, 0] = strength * 0.39
    self_weight = 1 - a - b
    # Estimate the probability of paint separately from the color shift.
    # An isolated missed detection should not lighten the whole track.
    on = np.abs(delta).max(axis=1) > 0
    state = np.column_stack((delta, on.astype(np.float32)))
    for _ in range(9):
        state = self_weight * state + a * state[back] + b * state[ahead]
    mass = state[:, 3:]
    opacity = np.clip((mass - 0.18) / 0.55, 0, 1)
    corrected = raw + state[:, :3] * (opacity / np.maximum(mass, 0.18))
    painted[index] = np.rint(corrected).clip(0, 255).astype(np.uint8)


def _entering_wrist_faces(masks, colors, gripper, exposed=None):
    """Fill a compact painted face clipped by the wrist camera boundary."""
    closed = gripper < 180
    pickup_events = np.flatnonzero(closed[1:] & ~closed[:-1]) + 1
    pickup = pickup_events[0] if len(pickup_events) else 0
    for t, (hsv, lab, alpha) in enumerate(masks):
        if colors[0] == "green" and t < pickup:
            # Desaturated green can be almost entirely below the frame.
            roi = np.s_[110:, :208]
            h, s, v = cv2.split(hsv[roi])
            loose = (h >= 69) & (h <= 88) & (s >= 78) & (v >= 61)
            seed = loose & (s >= 112) & (v >= 119)
            code = 3
        elif "yellow" in colors[:2] and t < pickup:
            # Exclude the treeline and require a warm, matte table below
            # the compact gold patch. A dark window rail may remain above.
            roi = np.s_[28:, :]
            h, s, v = cv2.split(hsv[roi])
            loose = (h >= 18) & (h <= 31) & (s >= 73) & (v >= 102)
            seed = loose & (h >= 20) & (s >= 96) & (v >= 181)
            code = 2
        elif colors[0] == "dark_blue" and colors[1] != "light_blue" and t < pickup:
            roi = np.s_[124:, 35:190]
            h, s, v = cv2.split(hsv[roi])
            loose = (h >= 98) & (h <= 111) & (s >= 101) & (v >= 86)
            seed = loose & (s >= 135) & (v >= 138)
            code = 5
        elif colors[:2] == ("green", "light_blue") and t > pickup and gripper[t] >= 180:
            # Motion blur at the outer edge lowers green saturation as the
            # open gripper moves away from the completed stack.
            roi = np.s_[:127, :65]
            h, s, v = cv2.split(hsv[roi])
            loose = (h >= 79) & (h <= 91) & (s >= 66) & (v >= 90)
            seed = loose & (s >= 92) & (v >= 142) & (h <= 88)
            code = 3
        elif colors[:2] == ("dark_blue", "light_blue") and abs(t - pickup) < 40:
            # A cropped cyan side can show no illuminated top surface.
            roi = np.s_[:110, 172:]
            h, s, v = cv2.split(hsv[roi])
            loose = (h >= 93) & (h <= 103) & (s >= 110) & (v >= 91)
            seed = loose & (s >= 157) & (v >= 108)
            code = 4
        else:
            yield hsv, lab, alpha
            continue
        n, ids, stats, _ = cv2.connectedComponentsWithStats(loose.astype(np.uint8))
        evidence = np.bincount(ids[seed], minlength=n)
        hole = np.bincount(ids[loose & (lab[roi] == 0)], minlength=n)
        x, y, w, z, area = stats.T
        if code == 3 and t < pickup:
            use = (y >= 4) & (w <= 28) & (z <= 37) & (evidence >= 12) & (hole >= 18)
            use |= (y > 42) & (w <= 11) & (z <= 35) & (evidence >= 4) & (hole >= 24)
        elif code == 3:
            use = (x <= 6) & (w <= 52) & (z <= 65) & (evidence >= 40) & (hole >= 55)
        elif code == 2:
            use = (w <= 29) & (z <= 46) & (evidence >= 30) & (hole >= 48)
            use &= ((x == 0) | (x+w == 224) | ((y >= 48) & (z <= 32)))
            for i in np.flatnonzero(use):
                table = np.s_[max(0, y[i]-8):y[i]+z[i]+8, max(0, x[i]-8):x[i]+w[i]+8]
                wood = (h[table] <= 22) & (s[table] >= 29) & (s[table] <= 109)
                if np.count_nonzero(wood) < 0.22 * wood.size:
                    use[i] = False
        elif code == 5:
            use = (y > 2) & (w <= 23) & (z <= 32) & (evidence >= 35) & (hole >= 28)
        else:
            use = (x+w == loose.shape[1]) & (w <= 30) & (evidence >= 18) & (hole >= 10)
        use &= (area >= 0.4*w*z) & (area > 30)
        if code == 3 and t < pickup:
            # The narrow slit between closed fingers can expose a very
            # dark strip while the robot is still approaching a block.
            use |= (x >= 101) & (x <= 114) & (y >= 65) & (w <= 6) & (hole >= 9) & closed[t]
        use[0] = False
        face = use[ids]
        if code in (2, 3, 5) and (face.any() or (evidence[1:] >= 45).any()):
            # Vertical sides are darker and warmer than the top. Recover
            # them only directly under an observed face, stopping at the
            # wood / cast shadow as soon as the paint hue disappears.
            if code == 2:
                side = (h >= 13) & (h <= 29) & (s >= 123) & (v >= 75)
            elif code == 3:
                side = (h >= 56) & (h <= 89) & (s >= 63) & (v >= 40)
            else:
                side = (h >= 99) & (h <= 119) & (s >= 89) & (v >= 32)
            if code in (3, 5) and t < pickup:
                # A fully labeled top may obscure the last few darker
                # rows, so retain the side even when the top has no gap.
                compact = (w <= 26) & (z <= 35) & (evidence >= 45)
                compact[0] = False
                top = compact[ids] & (lab[roi] == code)
                hidden = cv2.dilate(top.astype(np.uint8), np.ones((10, 1), np.uint8),
                                    anchor=(0, 9))
                missing = (hidden != 0) & side & (lab[roi] == 0)
                if np.count_nonzero(missing) >= 12:
                    face |= missing
            for _ in range(9):
                face[1:] |= side[1:] & face[:-1]
            if code == 3:
                near = cv2.dilate(face.astype(np.uint8), None, iterations=2)
                face |= (near != 0) & (h >= 68) & (h <= 87) & (s >= 54) & (v >= 84)
        fill = face & ((lab[roi] == 0) | ((code == 3) & (lab[roi] == 4)))
        lab[roi][fill] = code
        alpha[roi][fill] = 255
        if exposed is not None and code in (3, 5) and face.any():
            # Very thin areas at the edge of the image or in a gripper
            # slit have no pure foreground neighbor for coverage fitting.
            confident = face & ((s >= 95) | ((s >= 70) & (h >= 72) & (h <= 88)))
            exposed[t] = np.zeros_like(lab, bool)
            exposed[t][roi] = confident & (lab[roi] == code)
            alpha[exposed[t]] = 255
        yield hsv, lab, alpha


def _complete_main_blues(sequence, colors):
    """Retain dark blue sides in shadow at calibrated pickup and stack sites."""
    anchors = []
    for t, (hsv, lab, alpha) in enumerate(sequence):
        if t == 0:
            for role, name in enumerate(colors[:2]):
                if name not in COOL[1:]:
                    continue
                code = ALL_COLORS.index(name) + 1
                _, ids, stats, _ = cv2.connectedComponentsWithStats((lab == code).astype(np.uint8))
                if len(stats) > 1:
                    k = 1 + np.argmax(stats[1:, 4])
                    zone = cv2.dilate((ids == k).astype(np.uint8), None, iterations=2)
                    anchors.append((role, code, zone != 0))
        h, s, v = cv2.split(hsv)
        blue = (h >= 94) & (h <= 117) & (s >= 100) & (v >= 61)
        blue &= cv2.multiply(s, v, scale=1 / 255, dtype=cv2.CV_8U) >= 36
        for role, code, zone in anchors:
            # Shiny metal has a similar hue but lower saturation. Without
            # local evidence, require a connected patch of strong paint.
            support = cv2.dilate((lab == code).astype(np.uint8), None, iterations=4)
            face = blue & zone & ((support != 0) | (s >= 141) | (v <= 148))
            if role == 0 and colors[0] == "light_blue" and colors[1] != "dark_blue":
                # A side can reappear underneath a finger even if the top
                # has travelled well beyond the original pickup position.
                under = cv2.dilate((lab == code).astype(np.uint8), np.ones((17, 5), np.uint8),
                                   anchor=(2, 16))
                face |= blue & (under != 0) & (s >= 120) & (h <= 106) & (v <= 174)
            coherent = cv2.boxFilter(face.astype(np.uint8), -1, (5, 5), normalize=False)
            fill = face & (coherent >= 4) & ((lab == 0) | (lab == code))
            if role == 1 and colors[0] == "light_blue":
                fill |= face & (h >= 106) & (s >= 139)
            lab[fill] = code
            alpha[fill] = 255
        yield hsv, lab, alpha


def recolor_view(frames, main, colors, gripper, mapping):
    """Replace colors on the native image plane. The gray bars are never resampled."""
    if frames.shape[1:] != (224, 224, 3) or frames.dtype != np.uint8:
        raise ValueError("Expected 224x224 uint8 RGB")
    if np.any(frames[:, :28] != 114) or np.any(frames[:, 196:] != 114):
        raise ValueError("Expected 28 rows of gray letterbox padding on each side")
    if all(src == dest for src, dest in mapping.items()):
        return frames

    content = frames[:, ACTIVE_ROWS]
    original_content = content.copy()
    detect = np.stack([cv2.resize(f, (224, 224), interpolation=cv2.INTER_LINEAR)
                       for f in content])
    masks = _sequence(detect, main, colors)
    if main:
        if colors[0] != "red":
            masks = _recover_main_grasp(masks, detect, colors[0], gripper)
            masks = _bridge_main_faces(masks, detect, colors[0])
        if colors[1] == "yellow":
            masks = _bridge_main_faces(masks, detect, colors[1])
        if colors[1] == "yellow" or (colors[0] not in COOL[1:] and colors[1] in COOL[1:]):
            masks = _anchor_main_receiver(masks, colors, gripper)
    if set(colors[:2]) == {"light_blue", "dark_blue"}:
        masks = _separate_blue_pair(masks, main, colors, gripper)
    if main and any(c in COOL[1:] for c in colors[:2]):
        masks = _complete_main_blues(masks, colors)
    exposed = {}
    if not main and (colors[0] in ("green", "dark_blue") or "yellow" in colors[:2]):
        masks = _entering_wrist_faces(masks, colors, gripper, exposed)

    profiles = PROFILES["main" if main else "wrist"]
    before = np.array([profiles[c] for c in ALL_COLORS], np.float32)
    after = np.array([profiles[mapping[c]] for c in ALL_COLORS], np.float32)
    changed = np.array([False] + [mapping[c] != c for c in ALL_COLORS])
    # Sample classification at native pixel centers. A label is categorical,
    # so it must never be averaged with its neighbors or another object.
    rows = np.floor((np.arange(168) + 0.5) * (224 / 168)).astype(int)
    protected = []
    two_blues = set(colors[:2]) == {"light_blue", "dark_blue"}
    for t, (rgb, (_, label, alpha)) in enumerate(zip(content, masks, strict=True)):
        owner = label[rows]
        if not main and colors[0] == "dark_blue" and gripper[t] >= 180:
            # A saturated navy side may cross the lower edge of the pickup
            # crop as the arm approaches. Only trust paint directly under a
            # visible blue top, with wood to either side of a free block.
            top = (owner == 5).astype(np.uint8)
            count = cv2.countNonZero(top)
            if 85 <= count <= 1150:
                h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
                dark = (h >= 99) & (h <= 123) & (s >= 76) & (v >= 27) & (v <= 106)
                below = cv2.dilate(top, np.ones((13, 1), np.uint8), anchor=(0, 12))
                part = dark & (below != 0) & ((owner == 0) | (owner == 5))
                if np.count_nonzero(part) >= 23:
                    _, ids, stats, _ = cv2.connectedComponentsWithStats(part.astype(np.uint8))
                    wood = (h <= 25) & (s >= 25) & (s < 157) & (v >= 89)
                    for i in range(1, len(stats)):
                        x0, y0, w0, h0, size = stats[i]
                        if size < 23 or w0 < 7 or h0 < 3 or x0 < 7 or x0 + w0 > 217:
                            continue
                        band = slice(y0 - 4, y0+h0+1)
                        if max(wood[band, x0-7:x0].mean(), wood[band, x0+w0:x0+w0+7].mean()) < 0.51:
                            continue
                        y, x = np.nonzero(ids == i)
                        owner[y, x] = 5
                        alpha[rows[y], x] = 255
                        if t not in exposed:
                            exposed[t] = np.zeros_like(label, bool)
                        exposed[t][rows[y], x] = True
        if main and colors[0] == "yellow" and gripper[t] < 210:
            # A tiny yellow face can be only two camera rows high when
            # occluded by the fingers. Check native glints next to the
            # known face without crossing into the lime-colored fixture.
            face = owner == 2
            if 0 < np.count_nonzero(face) <= 72:
                nearby = cv2.dilate(face.astype(np.uint8), None) != 0
                h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
                clear = (h >= 23) & (h <= 35) & (v >= 153) & (s >= 25)
                clear |= (h >= 25) & (h <= 43) & (v >= 231) & (s >= 18)
                y, x = np.nonzero(nearby & clear & ((owner == 0) | face))
                owner[y, x] = 2
                alpha[rows[y], x] = 255
                exposed[t] = np.zeros_like(label, bool)
                exposed[t][rows[y], x] = True
        if not main and colors[0] == "yellow":
            _trim_yellow_top(rgb, owner)
            # Preserve calibrated mixed wood highlights. Treating them as
            # another paint edge would apply the foreground blend twice.
            mixed = (owner == 0) & (cv2.absdiff(original_content[t], rgb)[:, :, 1] > 0)
            y, x = np.nonzero(mixed)
            if len(y):
                protected.append((t, y, x, rgb[y, x].copy()))
        selected = changed[owner]
        if not selected.any():
            continue
        original = rgb[selected]
        source = owner[selected] - 1
        pix = cv2.cvtColor(original[:, None], cv2.COLOR_RGB2HSV)[:, 0]
        reference = before[source]
        target = after[source]
        sat = 0.38 + 0.62 * pix[:, 1] / reference[:, 1]
        white = (source == ALL_COLORS.index("yellow")) & (pix[:, 2] >= 240)
        sat[white] = np.maximum(sat[white], 0.73)
        value = pix[:, 2] / reference[:, 2]
        painted = np.empty_like(pix)
        painted[:, 0] = target[:, 0]
        painted[:, 1] = np.clip(sat * target[:, 1], 0, 255)
        painted[:, 2] = np.clip(value * target[:, 2], 0, 255)
        adjusted = cv2.cvtColor(painted[:, None], cv2.COLOR_HSV2RGB)[:, 0]
        opacity = (alpha[rows][selected] / np.float32(255))[:, None]
        rgb[selected] = np.rint(original * (1 - opacity) + adjusted * opacity)
        if t in exposed:
            y, x = np.nonzero(exposed.pop(t)[rows])
            protected.append((t, y, x, rgb[y, x].copy()))
        if main:
            # Preserve high-confidence paint in a razor-thin visible sliver.
            # The coverage estimator otherwise treats the entire strip as
            # a mixed boundary and leaves saturated blue between the jaws.
            thin = (source >= ALL_COLORS.index("light_blue")) & (pix[:, 1] >= 124)
            thin &= (pix[:, 0] >= 96) & (pix[:, 0] <= 116) & (pix[:, 2] >= 72)
            thin &= pix[:, 2] <= 172
            if colors[0] == "green":
                thin |= (source == 2) & (pix[:, 1] >= 78) & (pix[:, 2] < 115)
            if colors[0] == "yellow":
                thin |= (source == 1) & (pix[:, 1] >= 20) & (pix[:, 2] >= 232)
            if thin.any():
                y, x = np.nonzero(selected)
                y, x = y[thin], x[thin]
                protected.append((t, y, x, rgb[y, x].copy()))
        if two_blues or (main and colors[1] in COOL[1:]):
            # A thin receiver seen between two fingers can be only two
            # pixels high. Avoid replacing it with the upper block's color.
            transported = 1 + ALL_COLORS.index(colors[0])
            receiver = 1 + ALL_COLORS.index(colors[1])
            near = cv2.dilate((owner == transported).astype(np.uint8), None, iterations=3)
            y, x = np.nonzero((near != 0) & (owner == receiver))
            if len(y):
                protected.append((t, y, x, rgb[y, x].copy()))
    refine_boundaries(original_content, content)
    for t, y, x, values in protected:
        content[t, y, x] = values
    _stable_color_edits(original_content, content)
    if not main and colors[0] == "yellow":
        # The moving top face and its tabletop reflection can share nearly
        # the same RGB. Keep the local coverage estimate in the
        # mixed row even if the next frame contains more of the red face.
        for t, y, x, rim in protected:
            content[t, y, x] = np.rint(0.5 * rim + 0.5 * content[t, y, x])
    refine_shadows(original_content, content)
    return frames


def convert_episode(path, suite_dir):
    """Write a complete file in the destination directory before publishing it."""
    cv2.setNumThreads(1)
    with h5py.File(path, "r") as src:
        attrs = src.attrs
        episode = int(attrs["episode_index"])
        split = attrs["split"]
        if (attrs["resize_mode"] != "letterbox" or tuple(attrs["source_size"]) != (640, 480)
                or split != path.parents[1].name or path.stem != f"episode_{episode:05d}"):
            raise ValueError(f"Unexpected geometry or episode metadata in {path}")
        instruction = attrs["instruction"]
        source, base = parse_instruction_colors(instruction)
        mapping = build_color_bijection(source, base)
        colors = (source, base, *DISTRACTORS.get(episode, ()))
        out = suite_dir / SLUG / split / "data" / path.name
        out.parent.mkdir(parents=True, exist_ok=True)
        temp = out.with_suffix(".hdf5.tmp")
        proprio = src["proprio"][()]
        try:
            with h5py.File(temp, "w") as dst:
                dst.attrs.update({
                    "episode_index": episode, "task_index": 0, "task_slug": SLUG,
                    "instruction": TASK, "split": split, "augmentation": VERSION,
                    "resize_mode": "letterbox", "source_size": [640, 480],
                    "orig_task_id": int(attrs["task_index"]),
                    "original_instruction": instruction,
                    "color_mapping_json": json.dumps(mapping, sort_keys=True),
                    "is_recolored": instruction != TASK,
                })
                src.copy("action", dst)
                src.copy("proprio", dst)
                for camera in ("main", "wrist"):
                    key = f"observation/{camera}/rgb"
                    if len(src[key]) != len(proprio):
                        raise ValueError(f"Unaligned frames in {path} {camera}")
                    output = recolor_view(src[key][()], camera == "main", colors,
                                          proprio[:, 6], mapping)
                    dst.create_dataset(key, data=output, chunks=(1, 224, 224, 3),
                                       compression="lzf")
                    del output
            os.replace(temp, out)
        finally:
            temp.unlink(missing_ok=True)
    return episode, len(proprio)


def _write_json(path, payload):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def generate(input_root, output_root, workers, episodes=None):
    input_root, output_root = Path(input_root), Path(output_root)
    if input_root.resolve() == output_root.resolve():
        raise ValueError("Use distinct input and output roots")
    original = json.loads((input_root / "task_mapping.json").read_text(encoding="utf-8"))
    task_id = next(t["task_id"] for t in original["tasks"] if t["instruction"] == TASK)
    paths = {}
    split_ids = {"demo_clean": original["train_episodes"], "demo_val": original["val_episodes"]}
    for split, ids in split_ids.items():
        files = sorted((input_root / SUITE).glob(f"*/{split}/data/episode_*.hdf5"))
        if sorted(int(p.stem[8:]) for p in files) != sorted(ids):
            raise ValueError(f"The source files disagree with {split} in task_mapping.json")
        for path in files:
            episode = int(path.stem[8:])
            if episode in paths:
                raise ValueError(f"Duplicate episode {episode}")
            paths[episode] = path
    suite_dir = output_root / SUITE
    selected = sorted(paths if episodes is None else set(episodes))
    if not set(selected).issubset(paths):
        raise ValueError("Unknown episode index")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(convert_episode, paths[e], suite_dir) for e in selected]
        for i, job in enumerate(as_completed(jobs), 1):
            e, frames = job.result()
            print(f"{i}/{len(jobs)}  episode {e:05d}  {frames} frames", flush=True)

    arrays = {"action": [], "proprio": []}
    counts = {}
    for split, ids in split_ids.items():
        folder = suite_dir / SLUG / split / "data"
        if sorted(p.name for p in folder.glob("*.hdf5")) != [
                f"episode_{e:05d}.hdf5" for e in sorted(ids)]:
            raise ValueError(f"Incomplete output in {folder}. Run the full conversion first.")
        counts[split] = 0
        for episode in sorted(ids):
            with h5py.File(folder / f"episode_{episode:05d}.hdf5", "r") as f:
                if f.attrs["augmentation"] != VERSION or f.attrs["instruction"] != TASK:
                    raise ValueError(f"Inconsistent output for episode {episode}")
                counts[split] += len(f["action"])
                if split == "demo_clean":
                    for key in arrays:
                        arrays[key].append(f[key][()])

    meta = {key: original[key] for key in
            ("camera_names", "joint_names", "image_size", "source_size", "resize_mode")}
    meta.update(source_dataset=original["source_dataset"],
                conversion_input=str(input_root), augmentation=VERSION)
    stats_meta = dict(meta, task_suites=[SUITE], dataset_dirs={SUITE: str(suite_dir)},
                      split="demo_clean", valid_files=len(split_ids["demo_clean"]),
                      total_frames=counts["demo_clean"], color_space="RGB")
    stats = {k: summarize(np.concatenate(values)) for k, values in arrays.items()}
    _write_json(output_root / STATS, {"libero": dict(stats, meta=stats_meta)})
    task = dict(task_id=0, original_task_index=task_id, instruction=TASK, task_slug=SLUG,
                src_color="red", tgt_color="green", train_episodes=split_ids["demo_clean"],
                val_episodes=split_ids["demo_val"])
    mapping = dict(meta, suite_name=SUITE, output_dir=str(suite_dir),
                   stats_path=str(output_root / STATS), total_tasks=1, tasks=[task],
                   train_episode_count=len(task["train_episodes"]),
                   val_episode_count=len(task["val_episodes"]),
                   train_episodes=task["train_episodes"], val_episodes=task["val_episodes"],
                   train_frames=counts["demo_clean"], val_frames=counts["demo_val"])
    _write_json(output_root / "task_mapping.json", mapping)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_root", type=Path, default=INPUT)
    parser.add_argument("--output_root", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--episodes", nargs="+", type=int,
                        help="Rebuild these indices only in an existing complete dataset.")
    args = parser.parse_args()
    generate(args.input_root, args.output_root, args.workers, args.episodes)
