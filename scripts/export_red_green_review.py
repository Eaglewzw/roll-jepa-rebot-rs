"""Export time-aligned main/wrist views from the actual LetterBox tensors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess

import h5py
import numpy as np


def export(job):
    reference, target, folder = job
    index = int(target.stem.split("_")[-1])
    output = folder / f"ep{index:02}.mp4"
    temp = output.with_suffix(".tmp.mp4")
    with h5py.File(reference) as src, h5py.File(target) as dst:
        size = len(dst["proprio"])
        grip = dst["proprio"][:, 6]
        changes = np.flatnonzero(np.diff((grip > 180).astype(int))) + 1
        assert size == len(src["proprio"])
        assert src.attrs["episode_index"] == dst.attrs["episode_index"] == index
        if not output.exists() or output.stat().st_mtime_ns <= max(
                p.stat().st_mtime_ns for p in (reference, target, Path(__file__))):
            cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-s", "448x448",
                   "-pix_fmt", "rgb24", "-framerate", "25", "-i", "-", "-an", "-c:v",
                   "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "14",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp)]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
                for start in range(0, size, 32):
                    grid = np.empty((min(size-start, 32), 448, 448, 3), dtype=np.uint8)
                    for row, cam in enumerate(("main", "wrist")):
                        for col, f in enumerate((src, dst)):
                            grid[:, row*224:(row+1)*224, col*224:(col+1)*224] = (
                                f[f"observation/{cam}/rgb"][start:start+32])
                    writer.stdin.write(grid.tobytes())
            if writer.returncode:
                raise RuntimeError(f"Video export failed for {target}")
            temp.replace(output)
        info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams",
            "v:0", "-show_entries", "stream=nb_frames,width,height,avg_frame_rate", "-of", "json",
            str(output)]))["streams"][0]
        if (int(info["nb_frames"]), info["width"], info["height"], info["avg_frame_rate"]) != (
                size, 448, 448, "25/1"):
            raise ValueError(f"Inconsistent video for {target}")
        return dict(ep=index, frames=size, split=str(dst.attrs["split"]), changes=changes.tolist(),
                    version=str(dst.attrs["augmentation"]), original=str(src.attrs["instruction"]),
                    video="videos/" + output.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/rebot_b601_rs_hdf5_224_letterbox"))
    parser.add_argument("--target", type=Path, default=Path("data/rebot_b601_rs_red_green"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    folder = args.target / "review" / "videos"
    folder.mkdir(exist_ok=True, parents=True)
    refs = {p.name: p for p in args.source.rglob("episode_*.hdf5")}
    targets = sorted(args.target.rglob("episode_*.hdf5"), key=lambda p: p.name)
    if len(targets) != 60 or {p.name for p in targets} != set(refs):
        raise ValueError("Expected all 60 source and target episodes")
    jobs = [(refs[p.name], p, folder) for p in targets]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = []
        for result in pool.map(export, jobs):
            records.append(result)
            print("Verified", result["video"], result["frames"], flush=True)
    if sum(r["frames"] for r in records) != 35185:
        raise ValueError("Unexpected total frame count")
    version = json.loads((args.target / "task_mapping.json").read_text())["augmentation"]
    if {r["version"] for r in records} != {version}:
        raise ValueError("Video sources do not match the dataset version")
    for r in records:
        report = folder.parent / "quality" / f"ep{r['ep']:02d}.json"
        if report.exists():
            detail = json.loads(report.read_text())
            if detail.get("modified_ns") == targets[r["ep"]].stat().st_mtime_ns:
                r["small"] = detail.get("main_carry", {}).get("small_or_occluded", [])
    template = Path(__file__).with_name("red_green_review.html").read_text(encoding="utf-8")
    template = template.replace("<!-- version -->", version.split("_")[-1].upper())
    if (folder.parent / "comparison.mp4").is_file():
        template = template.replace("<!-- comparison -->",
                                    '<a href="comparison.mp4">原片、旧版与新版局部慢放</a>')
    (folder.parent / "index.html").write_text(
        template.replace("/*EPISODES*/[]", json.dumps(records).replace("<", r"\u003c")),
        encoding="utf-8")


if __name__ == "__main__":
    main()
