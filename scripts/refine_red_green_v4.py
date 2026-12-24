"""Refine the B601 V3 corpus using visible paint in the original 640x480 videos.

Run from a *separate* staging directory with data/ containing the LeRobot
source and its unmodified LetterBox conversion. The V3 root is read only.
Only confirmed local patches are replaced. The action and proprioception
arrays, task mapping, input geometry, train split and statistics stay fixed.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys

import cv2
import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.rebot_images import resize_rgb
from scripts.generate_red_green import _stable_color_edits, parse_instruction_colors

PRIOR = "red_green_letterbox_v3"
VERSION = "red_green_letterbox_v4"
DATASET = Path("data/rebot_b601_rs_red_green")
SCALE = 224 / 640

# Hand-tracked search areas in this particular set of 60 demonstrations.
# (episode, half width, half height, [(frame, x, y), ...]). Coordinates
# refer to the padded 224 view for annotation convenience. Between
# keyframes only the search area moves; no RGB or paint is propagated.
# A fully hidden block, a window rail, or a lime end cap is not a target.
TRACKS = [
    (17, 6, 6, [(141, 105, 101), (147, 105, 101)]),
    (17, 6, 6, [(166, 108, 104), (173, 108, 103)]),
    (18, 8, 8, [(175, 130, 106), (178, 147, 117), (181, 158, 120),
                 (182, 162, 122), (185, 166, 127), (188, 175, 133)]),
    (19, 6, 5, [(204, 140, 75), (206, 132, 74), (211, 119, 72), (214, 112, 76),
                 (220, 106, 86), (226, 104, 92), (231, 102, 85)]),
    (26, 6, 4, [(149, 148, 99), (152, 142, 98), (156, 135, 101), (161, 125, 102)]),
    (28, 5, 6, [(283, 105, 95), (286, 103, 103), (291, 100, 113)]),
    (33, 4, 3, [(258, 196, 107), (266, 196, 108)]),
    (34, 3, 3, [(179, 190, 100), (196, 190, 100), (202, 189, 104),
                 (206, 188, 108), (208, 185, 111), (209, 183, 112),
                 (210, 180, 113), (211, 179, 113), (212, 177, 114)]),
    (35, 4, 3, [(199, 187, 88), (213, 189, 88), (220, 187, 88), (229, 177, 80)]),
    (36, 5, 4, [(335, 187, 94), (342, 188, 92), (353, 187, 93)]),
    (37, 5, 4, [(171, 187, 103), (179, 187, 104)]),
    (49, 4, 3, [(151, 152, 92), (158, 150, 92), (164, 147, 95)]),
    (50, 4, 3, [(143, 157, 90), (155, 158, 90), (160, 156, 91),
                 (163, 154, 88), (166, 148, 84), (171, 128, 80)]),
    (53, 5, 6, [(160, 93, 116), (168, 92, 115), (179, 93, 106), (185, 94, 97)]),
    (56, 6, 7, [(65, 120, 100), (178, 120, 100), (201, 120, 98), (209, 120, 91)]),
    (57, 6, 5, [(124, 157, 90), (142, 156, 89), (150, 149, 84)]),
]

# Two pairs of blue blocks overlap in projection during repeated approaches.
# Each receiver is stationary in the main view. Its outline is measured
# before pickup in the video itself rather than inferred from the top block.
BASES = {5: (180, 335, 114, 106), 46: (272, 575, 99, 127)}
WRIST = {45: (38, 149), 53: (23, 35), 54: (24, 141)}
# Explicitly calibrated exceptions to the usual lit-face profile. A small
# shaded cyan side and a yellow glint call for different color evidence.
EXPOSURE = {17: "fragment", 19: "cool", 33: "glare", 34: "shade",
            35: "glare", 49: "glare", 50: "glare", 53: "fragment"}
# As the hand turns, a final dark corner disappears under the jaw while
# a small bright top edge emerges above it. Interpolating across the two
# separate visible surfaces would instead include the intervening metal.
OCCLUSION = {
    34: {213: ("corner", 175, 114, 1.25, .9),
         214: ("glint", 171, 105, 1.75, 1.5),
         215: ("glint", 169, 104, 2.1, 1.5)},
}


def regions(episode):
    requests = {"main": {}, "wrist": {}}
    for ep, rw, rh, points in TRACKS:
        if ep != episode:
            continue
        times, xs, ys = np.array(points).T
        for t in range(int(times[0]), int(times[-1])+1):
            requests["main"][t] = (EXPOSURE.get(ep, "carry"), np.interp(t, times, xs),
                                    np.interp(t, times, ys), rw, rh)
    requests["main"].update(OCCLUSION.get(episode, {}))
    if episode in BASES:
        lo, hi, x, y = BASES[episode]
        requests["main"].update({t: ("base", x, y, 8, 9) for t in range(lo, hi+1)})
    if episode in WRIST:
        lo, hi = WRIST[episode]
        requests["wrist"].update({t: ("wrist",) for t in range(lo, hi+1)})
    return requests


def decode(root, row, camera, indices, reference):
    """Check every selected native frame against the original LetterBox bytes."""
    video = f"observation.images.{camera}"
    prefix = "videos/" + video + "/"
    chunk = int(row[prefix+"chunk_index"])
    part = int(row[prefix+"file_index"])
    file = root / "videos" / video / f"chunk-{chunk:03d}" / f"file-{part:03d}.mp4"
    fps = json.loads((root / "meta/info.json").read_text())["fps"]
    offset = round(row[prefix+"from_timestamp"] * fps)
    cap = cv2.VideoCapture(str(file), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    cursor = None
    try:
        for t in sorted(indices):
            if cursor is None or t-cursor > 64:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, offset+t):
                    raise RuntimeError(f"Seek failed: {file} {offset+t}")
                cursor = t
            while cursor < t:
                if not cap.grab():
                    raise RuntimeError(f"Unexpected end of {file}")
                cursor += 1
            ok, bgr = cap.read()
            cursor += 1
            if not ok or bgr.shape != (480, 640, 3):
                raise RuntimeError(f"Invalid frame: {file} {offset+t}")
            image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if not np.array_equal(resize_rgb(image, (224, 224)), reference[t]):
                raise ValueError(f"Frame does not match original HDF5: {file} {offset+t}")
            yield t, image
    finally:
        cap.release()


def crop(x, y, rx, ry):
    i, j = round((x+.5)/SCALE), round((y-27.5)/SCALE)
    dx, dy = round(rx/SCALE), round(ry/SCALE)
    return np.s_[max(0, j-dy):min(480, j+dy), max(0, i-dx):min(640, i+dx)]


def compact(paint, core, min_pixels):
    n, ids, stats, _ = cv2.connectedComponentsWithStats(paint.astype(np.uint8))
    support = np.bincount(ids[core], minlength=n)
    keep = (support >= min_pixels) & (stats[:, 4] >= min_pixels+2)
    keep[0] = False
    return keep[ids]


def small_face(image, source, exposure="carry"):
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    if source == "yellow":
        paint = (h >= 21) & (h <= 40) & (s >= 17) & (v >= 129)
        core = (h >= 23) & (h <= 36) & (s >= 26) & (v >= 168)
        paint |= (h >= 22) & (h <= 46) & (s >= 12) & (v >= 206)
        core |= (h >= 24) & (h <= 43) & (s >= 18) & (v >= 216)
        if exposure == "glare":
            paint |= (h >= 17) & (h <= 75) & (s >= 5) & (v >= 198)
            core |= (h >= 21) & (h <= 71) & (s >= 7) & (v >= 210)
        if exposure == "cool":
            paint |= (h >= 23) & (h <= 46) & (s >= 28) & (v >= 145)
            core |= (h >= 26) & (h <= 42) & (s >= 52) & (v >= 162)
        return compact(paint, core, 6)
    if source == "green":
        paint = (h >= 72) & (h <= 96) & (s >= 44) & (v >= 58)
        core = (h >= 75) & (h <= 94) & (s >= 66) & (v >= 68)
        if exposure == "fragment":
            # Narrow strips seen against the window have diminished chroma.
            paint |= (h >= 77) & (h <= 98) & (s >= 34) & (v >= 50)
            core |= (h >= 80) & (h <= 95) & (s >= 47) & (v >= 68)
        return compact(paint, core, 5)
    if source == "light_blue":
        if exposure == "corner":
            paint = (h >= 100) & (h <= 108) & (s >= 78) & (v >= 63) & (v < 130)
            core = (h >= 102) & (h <= 107) & (s >= 96) & (v >= 78)
            return compact(paint, core, 4)
        if exposure == "glint":
            paint = (h >= 92) & (h <= 106) & (s >= 64) & (v >= 100)
            core = (h >= 94) & (h <= 102) & (s >= 103) & (v >= 135)
            return compact(paint, core, 5)
        if exposure == "shade":
            paint = (h >= 98) & (h <= 112) & (s >= 78) & (v >= 61)
            core = (h >= 100) & (h <= 110) & (s >= 102) & (v >= 80)
            return compact(paint, core, 6)
        paint = (h >= 92) & (h <= 105) & (s >= 76) & (v >= 92)
        core = (h >= 94) & (h <= 102) & (s >= 107) & (v >= 125)
        return compact(paint, core, 10)
    raise ValueError(source)


def receiver(image, initial):
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    ih, isat, iv = cv2.split(cv2.cvtColor(initial, cv2.COLOR_RGB2HSV))
    footprint = (ih >= 92) & (ih <= 110) & (isat >= 93) & (iv > 78)
    footprint = cv2.dilate(footprint.astype(np.uint8), None, iterations=2) != 0
    low = np.indices(h.shape)[0] >= h.shape[0] / 2 + 4
    cyan = (h >= 91) & (s >= 76) & (v >= 82) & footprint
    cyan &= (h <= 102) | ((h <= 105) & (v <= 211)) | ((h <= 107) & low & (v <= 177))
    cyan = compact(cyan, cyan & (s >= 115), 8)
    return cv2.morphologyEx(cyan.astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((5, 5), np.uint8)).astype(bool)


def wrist_face(image, prior, source):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    red = cv2.subtract(prior[28:196, :, 0], prior[28:196, :, 1]) >= 24
    support = cv2.dilate(red.astype(np.uint8), None, iterations=6)
    near = cv2.resize(support, (640, 480), interpolation=cv2.INTER_NEAREST) != 0
    if source == "green":
        paint = (h >= 62) & (h <= 86) & (s >= 59) & (v >= 64)
        core = (h >= 70) & (h <= 82) & (s >= 98) & (v >= 95)
        return compact(paint & near, core & near, 12)
    paint = (h >= 95) & (h <= 119) & (s >= 76) & (v >= 33)
    core = (h >= 98) & (h <= 112) & (s >= 137) & (v >= 108)
    return compact(paint & near, core & near, 110)


def refine(image, prior, source, area, initial=None):
    """Render at camera resolution, then project paint coverage by area."""
    kind = area[0]
    if kind == "wrist":
        mask = wrist_face(image, prior, source)
    else:
        region = crop(*area[1:])
        mask = np.zeros(image.shape[:2], bool)
        if kind == "base":
            mask[region] = receiver(image[region], initial[region])
        else:
            mask[region] = small_face(image[region], source, kind)
    if not mask.any():
        return prior
    rgb = image.copy()
    hsv = cv2.cvtColor(image[mask, None], cv2.COLOR_RGB2HSV)
    green = kind == "base"
    hsv[..., 0] = 88 if green else (176 if kind == "wrist" else 175)
    hsv[..., 1] = np.clip(97 + 0.40*hsv[..., 1], 124, 200)
    hsv[..., 2] = np.rint(hsv[..., 2] * (0.86 if green else 0.91))
    rgb[mask] = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[:, 0]
    candidate = resize_rgb(rgb, (224, 224))[28:196]
    covered = cv2.resize(mask.astype(np.float32), (224, 168), interpolation=cv2.INTER_AREA)
    before = prior[28:196]
    r, g, b = cv2.split(before.astype(np.int16))
    if green:
        wrong = (r > g-4) | (b > g+18)
        good = (cv2.subtract(candidate[..., 1], candidate[..., 0]) > 8) | (covered > .33)
    else:
        wrong = (r-g < 34) | (r-b < 20)
        if kind == "wrist":
            wrong &= (b-r > 8) | (g-r > 8)
        good = (cv2.subtract(candidate[..., 0], candidate[..., 1]) >= 8) | (covered > .55)
    accept = (covered >= .24) & wrong & good
    out = prior.copy()
    out[28:196][accept] = candidate[accept]
    return out


def stabilize(raw, prior, proposals):
    """Regularize corrections only along local tracks of matching input RGB."""
    changed = np.any(prior != proposals, axis=-1)
    if not changed.any():
        return proposals
    output = proposals.copy()
    _stable_color_edits(raw, output)
    # Do not touch pre-existing edits elsewhere, including another object
    # at the same image location before or after an occlusion.
    adjacent = changed.copy()
    close = np.max(cv2.absdiff(raw[1:].reshape(-1, 224, 3), raw[:-1].reshape(-1, 224, 3)),
                   axis=2).reshape(changed[1:].shape) < 19
    for _ in range(5):
        adjacent[1:] |= adjacent[:-1] & close
        adjacent[:-1] |= adjacent[1:] & close
    output[~adjacent] = prior[~adjacent]
    return output


def build_one(job):
    e, prior_path, original_path, dest, raw_root, row = job
    cv2.setNumThreads(1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".hdf5.part")
    changes = {}
    try:
        shutil.copyfile(prior_path, temp)
        with h5py.File(temp, "r+") as result, h5py.File(original_path, "r") as original:
            if result.attrs["augmentation"] != PRIOR or result.attrs["episode_index"] != e:
                raise ValueError(f"Expected V3 episode {e}")
            source, _ = parse_instruction_colors(result.attrs["original_instruction"])
            result.attrs["augmentation"] = VERSION
            for camera, jobs in regions(e).items():
                if not jobs:
                    continue
                key = f"observation/{camera}/rgb"
                initial = None
                ids = set(jobs)
                if e in BASES and camera == "main":
                    ids.add(0)
                lo, hi = max(0, min(jobs)-8), min(len(result[key]), max(jobs)+9)
                prior = result[key][lo:hi]
                proposals = prior.copy()
                for t, image in decode(raw_root, row, camera, ids, original[key]):
                    if t == 0:
                        initial = image
                        continue
                    proposals[t-lo] = refine(image, prior[t-lo], source, jobs[t], initial)
                output = stabilize(original[key][lo:hi], prior, proposals)
                for t, (before, after) in enumerate(zip(prior, output), lo):
                    delta = np.any(before != after, axis=2)
                    if delta.any():
                        result[key][t] = after
                        changes.setdefault(camera, []).append([
                            t, *cv2.boundingRect(delta.astype(np.uint8)), int(delta.sum())])
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)
    return e, changes


def generate(args):
    raw = args.raw_root
    prior = args.v3_root
    output = args.output_root
    if output.resolve() in (prior.resolve(), raw.resolve(), args.original_root.resolve()):
        raise ValueError("Use a separate V4 output directory")
    meta = pd.concat([pd.read_parquet(f) for f in sorted((raw/"meta/episodes").rglob("*.parquet"))])
    rows = meta.set_index("episode_index").to_dict("index")
    originals = {p.name: p for p in args.original_root.rglob("episode_*.hdf5")}
    jobs = []
    for p in sorted(prior.rglob("episode_*.hdf5")):
        e = int(p.stem.split("_")[-1])
        if args.episodes is None or e in args.episodes:
            jobs.append((e, p, originals[p.name], output / p.relative_to(prior), raw, rows[e]))
    expected = set(range(60) if args.episodes is None else args.episodes)
    if {job[0] for job in jobs} != expected or len(jobs) != len(expected):
        raise ValueError("Expected unique V3 inputs for every requested episode")
    report = output / "refinement.json"
    edits = json.loads(report.read_text())["edits"] if args.episodes and report.exists() else {}
    with ProcessPoolExecutor(args.workers) as pool:
        for e, changes in pool.map(build_one, jobs):
            edits[str(e)] = changes
            print(f"Episode {e:02d}: {sum(map(len, changes.values()))} edited frames", flush=True)
    for name in ("task_mapping.json", "rebot_b601_stats_proprio7.json"):
        obj = json.loads((prior/name).read_text())
        metadata = obj if name.startswith("task") else obj["libero"]["meta"]
        if metadata["augmentation"] != PRIOR:
            raise ValueError(f"Expected V3 metadata in {name}")
        metadata["augmentation"] = VERSION
        dirs = {"rebot_b601_rs": str(DATASET/"rebot_b601_rs")}
        if name.startswith("task"):
            metadata["output_dir"] = dirs["rebot_b601_rs"]
            metadata["stats_path"] = str(DATASET/"rebot_b601_stats_proprio7.json")
        else:
            metadata["dataset_dirs"] = dirs
        (output/name).write_text(json.dumps(obj, indent=2, ensure_ascii=False)+"\n")
    summary = dict(version=VERSION, prior=PRIOR, columns=["frame", "x", "y", "width", "height", "pixels"], edits=edits)
    report.write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/rebot_b601_rs_single_arm_block_stacking"))
    parser.add_argument("--original-root", type=Path, default=Path("data/rebot_b601_rs_hdf5_224_letterbox"))
    parser.add_argument("--v3-root", type=Path, default=ROOT/DATASET)
    parser.add_argument("--output-root", type=Path, default=DATASET)
    parser.add_argument("--episodes", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=5)
    generate(parser.parse_args())
