"""Audit frame instability directly in the paired 224px source and converted HDF5.

First use --version red_green_letterbox_v1 --output-root OLD --report-dir TEMP
to capture the baseline. Then use --baseline TEMP/temporal.json --reference-root OLD
with --output-root NEW. A later run can compare the same source to the archived
baseline without OLD by omitting --reference-root. For V3 and later, --prior-root points
to the preceding version of HDF5 and its temporal report, while the gate remains relative to V1.
No generator masks are used.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

if __package__:
    from .audit_red_green import SRC, DST, SLUG, SUITE, DRIFT_POINTS, check
else:
    from audit_red_green import SRC, DST, SLUG, SUITE, DRIFT_POINTS, check


VERSION = "red_green_letterbox_v4"
BASELINE = "red_green_letterbox_v1"
CAMERAS = ("main", "wrist")
# Each row of the visual sheet shows the same five moments in all three versions.
WATCH = {
    "main": [(2, 172), (15, 256), (18, 1146), (36, 488), (38, 274)],
    "wrist": [(1, 350), (4, 236), (5, 89), (14, 101), (20, 47), (21, 132),
              (26, 40), (27, 48), (28, 50), (34, 326), (39, 61), (40, 54),
              (51, 138), (52, 32), (53, 46)],
}
# One event is a pixel at a fixed location and a particular adjacent frame pair.
# Thresholds refer to 8-bit RGB, with no lossy video decoding or optical flow.
METRICS = ("jump", "return", "trail", "drift4", "drift10")
CLUSTER_LIMIT = {"jump": 50, "return": 25, "trail": 18, "drift4": 15, "drift10": 15}
# EP36 changes from a yellow face to a near-white glint on that same face.
# These 45 candidate pixels in the input have RGB channels >= 221 at t=593.
# Bind the review to both raw frames, the exact candidate mask and RGB at
# those locations in both converted frames. Retain the raw alert in the report.
GLINT = "2128e62af53063318bf7402c82c4a65b0b3571c74a11e271c087ec1854406ac9"


def delta(a, b):
    layers = cv2.split(cv2.absdiff(a.reshape(-1, 224, 3), b.reshape(-1, 224, 3)))
    return cv2.max(layers[0], cv2.max(layers[1], layers[2])).reshape(a.shape[:-1])


def chroma(a):
    r, g, b = cv2.split(a.reshape(-1, 224, 3))
    return (cv2.max(r, cv2.max(g, b)) - cv2.min(r, cv2.min(g, b))).reshape(a.shape[:-1])


def returned(x, y, jumps):
    """A large jump followed by return to the initial color within 1..3 frames."""
    found = np.zeros_like(jumps)
    i, u, v = np.nonzero(jumps)
    if len(i):
        src, dst = x[i, u, v].astype(int), y[i, u, v].astype(int)
        for k in (2, 3, 4):
            j = np.minimum(i + k, len(x) - 1)
            back = ((np.abs(x[j, u, v] - src).max(1) <= 12)
                    & (np.abs(y[j, u, v] - dst).max(1) <= 20))
            found[i[back], u[back], v[back]] = True
    return found


def drift(x, y, n, lag):
    """Detect a short cross-fade despite small adjacent changes.

    All intermediate source samples must stay within 14 units of the
    first, and the two endpoints within 10. Report the last frame.
    """
    size = min(n, len(x)-lag)
    if size <= 0:
        return np.empty((0, 168, 224), dtype=bool)
    d = slice(lag, lag+size)
    m = (delta(x[:size], x[d]) <= 10) & (delta(y[:size], y[d]) >= 58)
    if m.any():
        i, u, v = np.nonzero(m)
        initial = x[i, u, v].astype(int)
        for j in range(1, lag):
            m[i, u, v] &= (np.abs(x[i+j, u, v] - initial).max(1) <= 14)
    return m


def events(x, y, n):
    before, after = slice(None, n), slice(1, n+1)
    dx = delta(x[before], x[after])
    dy = delta(y[before], y[after])
    jump = (dx <= 8) & (dy >= 42)
    # Probe for paint left behind when a strongly colored source disappears.
    # Use only changing raw locations, and require that output stayed close to
    # its previous color, suppressing genuine object motion and stationary wood.
    c = chroma(x[:n+1])
    trail = ((dx >= 45) & (dy <= 18) & (c[before] >= 75) & (c[after] <= 35)
             & (chroma(y[after]) >= 65) & (delta(x[after], y[after]) >= 45))
    masks = (jump, returned(x, y, jump), trail, drift(x, y, n, 4), drift(x, y, n, 10))
    return masks, int(((dx <= 4) & (dy >= 20)).sum())


def shadow(raw, out):
    # EP1/355: crossing from the shadow toward the green block, the red
    # channel suppression should increase without isolated reversals.
    roi = np.s_[355, 136:157, 169:186, 0]
    amount = raw[roi].astype(int) - out[roi]
    drops = -np.diff(amount, axis=1)
    return {"drops": int((drops > 15).sum()), "maximum": int(drops.max())}


def record(rows, start, mask):
    """Store every nonempty transition with the largest 8-connected component."""
    counts = mask.sum(axis=(1, 2))
    for i in np.flatnonzero(counts):
        n = int(counts[i])
        if n == 1:
            yy, xx = divmod(int(mask[i].argmax()), 224)
            w = h = size = 1
        else:
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask[i].view(np.uint8))
            xx, yy, w, h, size = map(int, stats[1+stats[1:, 4].argmax()])
        rows.append([start+int(i)+1, n, size, xx+w//2, yy+28+h//2])


def inspect(job):
    p, q, version = job
    ep = int(p.stem[8:])
    result = {"episode": ep, "mtime_ns": q.stat().st_mtime_ns}
    with h5py.File(p) as a, h5py.File(q) as b:
        check(b.attrs["augmentation"] == version, q, "version")
        for cam in CAMERAS:
            key = f"observation/{cam}/rgb"
            raw, out = a[key], b[key]
            check(raw.shape == out.shape == (len(a["action"]), 224, 224, 3), q, cam)
            rec = {k: [] for k in METRICS}
            rec["fine"] = 0
            if ep == 1 and cam == "wrist":
                rec["shadow"] = shadow(raw, out)
            src_hash, dst_hash = sha256(), sha256()
            for t in range(0, len(raw)-1, 48):
                n = min(48, len(raw)-1-t)
                slc = np.s_[t:t+n+10, 28:196]
                x, y = raw[slc], out[slc]
                end = n + int(n+t == len(raw)-1)
                src_hash.update(x[:end])
                dst_hash.update(y[:end])
                masks, count = events(x, y, n)
                rec["fine"] += count
                if cam == "wrist" and ep == 36 and t <= 592 < t+n:
                    idx = 592-t
                    m = masks[2][idx]
                    digest = sha256(x[idx:idx+2].tobytes()+m.tobytes()
                                    +y[idx:idx+2, m].tobytes()).hexdigest()
                    rec["glint"] = dict(pixels=int(m.sum()), digest=digest, reviewed=digest == GLINT)
                for metric, mask in zip(METRICS, masks):
                    lag = {"drift4": 4, "drift10": 10}.get(metric, 1)
                    record(rec[metric], t+lag-1, mask)
            rec.update(source_sha256=src_hash.hexdigest(), converted_sha256=dst_hash.hexdigest(),
                       pairs=len(raw)-1)
            result[cam] = rec
    return result


def summarize(rows):
    result = {}
    for cam in CAMERAS:
        s = {"pairs": sum(r[cam]["pairs"] for r in rows)}
        s["fine"] = sum(r[cam]["fine"] for r in rows)
        if cam == "wrist":
            for r in rows:
                for key in ("shadow", "glint"):
                    if key in r[cam]:
                        s[key] = r[cam][key]
        for key in METRICS:
            vals = [[r["episode"], *x] for r in rows for x in r[cam][key]]
            s[key] = dict(pixels=sum(v[2] for v in vals), pairs=len(vals),
                          pairs_20px=sum(v[2] >= 20 for v in vals),
                          top=sorted(vals, key=lambda v: -v[2])[:10],
                          clusters=sorted(vals, key=lambda v: -v[3])[:10],
                          flags=[v for v in vals if v[3] >= CLUSTER_LIMIT[key]])
        result[cam] = s
    return result


def visual(paths, old, new, cam, ep, t, x, y, step=1):
    """Same crop at five zero-based frame numbers, including the actual jump."""
    x, y = np.clip(x-44, 0, 136), np.clip(y-44, 28, 108)
    a = max(0, t-step)
    images, versions = [], ["original"]
    for loc in (paths, old, new):
        with h5py.File(loc[ep]) as f:
            if loc is not paths:
                versions.append(f.attrs["augmentation"].rsplit("_", 1)[-1])
            k = f[f"observation/{cam}/rgb"]
            start = min(a, len(k)-1-4*step)
            frames = k[start:start+5*step:step, y:y+88, x:x+88]
        strip = np.hstack(frames)[:, :, ::-1]
        strip = cv2.resize(strip, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        images.append(strip)
    header = np.full((24, strip.shape[1], 3), 32, np.uint8)
    cv2.putText(header, f"EP{ep} {cam}   {start} - {start+4*step} step {step}    x{x} y{y}     {' / '.join(versions)}",
                (8, 17), cv2.FONT_HERSHEY_SIMPLEX, .52, (240, 240, 240))
    return np.vstack([header, *images])


def drift_gallery(files, directory):
    for cam, points in DRIFT_POINTS.items():
        strips = []
        for ep, t, x, y in points:
            panel = visual(*files, cam, ep, t-1, x, y)
            strips.append(cv2.resize(panel, (440, 276), interpolation=cv2.INTER_AREA))
        if len(strips) % 2:
            strips.append(np.zeros_like(strips[0]))
        grid = np.vstack([np.hstack(strips[i:i+2]) for i in range(0, len(strips), 2)])
        cv2.imwrite(str(directory / f"drift_{cam}.png"), grid)


def compare(baseline, current, files, directory):
    check(baseline["version"] == BASELINE, directory, "wrong baseline")
    rows, refs = current["rows"], baseline["rows"]
    check(len(rows) == len(refs), directory, "episode count")
    problems, cases = [], []
    for r, old in zip(rows, refs):
        check(r["episode"] == old["episode"], directory, "episode order")
        for cam in CAMERAS:
            check(r[cam]["source_sha256"] == old[cam]["source_sha256"], directory,
                  f"source mismatch {r['episode']} {cam}")
    if files:
        drift_gallery(files, directory)
    for cam in CAMERAS:
        a, b = [z["summary"][cam] for z in (baseline, current)]
        if b["fine"] * 2 > a["fine"]:
            problems.append([cam, "fine", "less than 50% reduction"])
        if cam == "wrist":
            if b["shadow"]["drops"]:
                problems.append([cam, "shadow", b["shadow"]["drops"]])
            if files:
                cv2.imwrite(str(directory / "shadow.png"), visual(*files, cam, 1, 355, 179, 144))
        for m in METRICS:
            flags = b[m]["flags"]
            if cam == "wrist" and m == "trail" and b["glint"]["reviewed"]:
                flags = [p for p in flags if p[:2] != [36, 593]]
            if flags:
                problems.append([cam, m, "large cluster", len(flags)])
            if m != "trail" and b[m]["pixels"]*2 > a[m]["pixels"]:
                problems.append([cam, m, "less than 50% reduction"])
        for ep, t in WATCH[cam]:
            prev, now = [next((v for v in z[ep][cam]["jump"] if v[0] == t), [t, 0, 0, 112, 112])
                         for z in (refs, rows)]
            cases.append([ep, cam, t, prev[1], now[1]])
            if files:
                name = directory / f"watch_{cam}_{ep:02}_{t}.png"
                cv2.imwrite(str(name), visual(*files, cam, ep, t, *prev[3:]))
        if files:
            for m in METRICS:
                for suffix in ("top", "clusters"):
                    if b[m][suffix]:
                        ep, t, _, _, x, y = b[m][suffix][0]
                        name = directory / f"peak_{cam}_{m}_{suffix}.png"
                        shift = {"drift4": 3, "drift10": 7}.get(m, 0)
                        step = 3 if m == "drift10" else 1
                        cv2.imwrite(str(name), visual(*files, cam, ep, t-shift, x, y, step))
    return {"issues": problems, "fixed_cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=SRC)
    parser.add_argument("--output-root", type=Path, default=DST)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--baseline", type=Path, help="v1 temporal.json")
    visual_reference = parser.add_mutually_exclusive_group()
    visual_reference.add_argument("--reference-root", type=Path, help="v1 HDF5, for the comparison sheets")
    visual_reference.add_argument("--prior-root", type=Path, help="previous HDF5 dataset and its archived review")
    parser.add_argument("--version", default=VERSION, choices=(BASELINE, "red_green_letterbox_v2", "red_green_letterbox_v3", VERSION))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    d = args.report_dir or args.output_root / "review/quality"
    d.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    paths = sorted((args.input_root / SUITE).glob("*/*/data/*.hdf5"), key=lambda p: p.name)
    check([int(p.stem[8:]) for p in paths] == list(range(60)), args.input_root, "episode IDs")

    def paired(root):
        return [root / SUITE / SLUG / p.parents[1].name / "data" / p.name for p in paths]

    outputs = paired(args.output_root)
    root = args.reference_root or args.prior_root
    refs = paired(root) if root else []
    stamps = {p: p.stat().st_mtime_ns for p in paths+outputs+refs}
    if args.version != BASELINE:
        base = args.baseline or args.output_root / "review/quality/temporal_v1.json"
        baseline = json.loads(base.read_text())
        prior = baseline
        if args.prior_root:
            prior = json.loads((root / "review/quality/temporal.json").read_text())
            prior_version = {"red_green_letterbox_v3": "red_green_letterbox_v2",
                             VERSION: "red_green_letterbox_v3"}[args.version]
            check(prior["version"] == prior_version
                  and len(prior["rows"]) == len(paths), root, "wrong previous report")
        for p, r, src in zip(refs, prior["rows"], baseline["rows"]):
            check(stamps[p] == r["mtime_ns"], p, "reference changed since baseline scan")
            check(all(r[c]["source_sha256"] == src[c]["source_sha256"] for c in CAMERAS),
                  p, "comparison source mismatch")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for r in pool.map(inspect, ((p, q, args.version) for p, q in zip(paths, outputs))):
            rows.append(r)
            print(r["episode"], {c: [sum(v[1] for v in r[c][m]) for m in METRICS]
                                 for c in CAMERAS}, flush=True)
    summary = summarize(rows)
    results = dict(version=args.version, summary=summary, rows=rows,
                   columns=["frame", "pixels", "largest_8_connected", "center_x", "center_y"])
    if args.version != BASELINE:
        files = (paths, refs, outputs) if refs else None
        results.update(compare(baseline, results, files, d))
    for path, stamp in stamps.items():
        check(path.stat().st_mtime_ns == stamp, path, "file changed during review")
    if args.version != BASELINE:
        (d / "temporal_v1.json").write_text(json.dumps(baseline, separators=(",", ":")))
        if args.prior_root:
            tag = prior_version.rsplit("_", 1)[-1]
            (d / f"temporal_{tag}.json").write_text(json.dumps(prior, separators=(",", ":")))
    (d / "temporal.json").write_text(json.dumps(results, separators=(",", ":")))
    (d / "temporal_summary.json").write_text(json.dumps({k: v for k, v in results.items()
                                                        if k != "rows"}, indent=2))
    for cam, stats in summary.items():
        for m in METRICS:
            print(cam, m, stats[m]["pixels"], stats[m]["clusters"][:2])
    if results.get("issues"):
        print(results["issues"])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
