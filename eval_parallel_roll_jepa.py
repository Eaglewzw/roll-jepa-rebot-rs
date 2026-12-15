import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time
import traceback

import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from utils.training import set_seed, validate_proprio_mode
from eval_roll_jepa import MAX_STEPS, LiberoJEPA5BPTTEvaluator
from utils.libero_env_roll_jepa import create_libero_env, get_task_suite
from utils.video_utils_roll_jepa import save_rollout_video

_WORKER_EVALUATOR = None
_WORKER_MAX_STEPS = 0
_WORKER_SAVE_VIDEO = False
_WORKER_SEED = 0


def _initialize_worker(
    config_path, checkpoint_path, task_suite_name, output_dir,
    max_steps, save_video, seed,
):
    global _WORKER_EVALUATOR
    global _WORKER_MAX_STEPS
    global _WORKER_SAVE_VIDEO
    global _WORKER_SEED
    torch.set_num_threads(1)
    set_seed(seed)
    _WORKER_EVALUATOR = LiberoJEPA5BPTTEvaluator(
        config_path, checkpoint_path, task_suite_name, seed
    )
    _WORKER_EVALUATOR.output_dir = Path(output_dir)
    _WORKER_MAX_STEPS = max_steps
    _WORKER_SAVE_VIDEO = save_video
    _WORKER_SEED = seed


def _build_work_items(task_count, num_trials, num_workers):
    worker_count = min(num_workers, task_count * num_trials)
    chunks_per_task = min(
        num_trials, (worker_count + task_count - 1) // task_count
    )
    work_items = []
    for task_index in range(task_count):
        for chunk_index in range(chunks_per_task):
            episode_start = chunk_index * num_trials // chunks_per_task
            episode_end = (chunk_index + 1) * num_trials // chunks_per_task
            work_items.append((task_index, episode_start, episode_end))
    return worker_count, work_items


def _evaluate_task(work_item):
    task_index, episode_start, episode_end = work_item
    evaluator = _WORKER_EVALUATOR
    task = evaluator.task_suite.get_task(task_index)
    if task.name not in evaluator.task_names:
        raise KeyError(f"Task {task.name} was not present during training")
    model_task_id = evaluator.task_names.index(task.name)
    env, task_description = create_libero_env(
        task, resolution=evaluator.config.inference.get("render_resolution", evaluator.config.dataset.image_size[0])
    )
    initial_states = evaluator.task_suite.get_task_init_states(task_index)
    max_steps = _WORKER_MAX_STEPS or MAX_STEPS[evaluator.task_suite_name]
    successes = 0
    try:
        for episode in range(episode_start, episode_end):
            set_seed(_WORKER_SEED + task_index * 100_000 + episode)
            success, images = evaluator.run_episode(
                env, model_task_id, initial_states[episode], max_steps,
                save_video=_WORKER_SAVE_VIDEO,
            )
            successes += int(success)
            if _WORKER_SAVE_VIDEO:
                save_rollout_video(
                    images,
                    evaluator.output_dir
                    / f"{task.name}_episode_{episode:03d}_{'success' if success else 'failure'}.mp4",
                )
    finally:
        env.close()
    episodes = episode_end - episode_start
    return {
        "task_index": task_index,
        "task_name": task.name,
        "task_description": task_description,
        "episode_start": episode_start,
        "episode_end": episode_end,
        "successes": successes,
        "episodes": episodes,
        "success_rate": successes / episodes,
    }


def _merge_task_results(results):
    merged = {}
    for result in sorted(
        results, key=lambda item: (item["task_index"], item["episode_start"])
    ):
        task_result = merged.setdefault(result["task_index"], {
            "task_index": result["task_index"],
            "task_name": result["task_name"],
            "task_description": result["task_description"],
            "successes": 0,
            "episodes": 0,
        })
        task_result["successes"] += result["successes"]
        task_result["episodes"] += result["episodes"]
    ordered_results = sorted(merged.values(), key=lambda item: item["task_index"])
    for result in ordered_results:
        result["success_rate"] = result["successes"] / result["episodes"]
    return ordered_results


def _make_summary(args, results, num_workers, complete, skipped_chunks=None):
    skipped_chunks = list(skipped_chunks or [])
    ordered_results = _merge_task_results(results)
    total_episodes = sum(result["episodes"] for result in ordered_results)
    total_successes = sum(result["successes"] for result in ordered_results)
    total_skipped_episodes = sum(chunk["episodes"] for chunk in skipped_chunks)
    return {
        "task_suite": args.task_suite,
        "checkpoint": str(Path(args.checkpoint)),
        "num_workers": num_workers,
        "use_proprio": args.use_proprio,
        "complete": complete and not skipped_chunks,
        "total_episodes": total_episodes,
        "expected_episodes": total_episodes + total_skipped_episodes,
        "total_successes": total_successes,
        "total_skipped_episodes": total_skipped_episodes,
        "skipped_chunks": skipped_chunks,
        "success_rate": total_successes / max(total_episodes, 1),
        "tasks": {
            result["task_name"]: {
                key: value for key, value in result.items()
                if key not in ("task_index", "task_name")
            }
            for result in ordered_results
        },
    }


def _save_summary(output_dir, summary):
    output_path = output_dir / "success_rates.json"
    temporary_path = output_dir / "success_rates.json.tmp"
    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    temporary_path.replace(output_path)


def _evaluate_work_item_process(work_item, initargs, connection):
    try:
        _initialize_worker(*initargs)
        result = _evaluate_task(work_item)
        connection.send({"status": "completed", "result": result})
    except Exception:
        connection.send({"status": "error", "traceback": traceback.format_exc()})
    finally:
        connection.close()


def _close_process(process, connection, force=False):
    connection.close()
    if force and process.is_alive():
        process.terminate()
    process.join(timeout=5)
    if process.is_alive():
        process.kill()
        process.join(timeout=5)
    if process.is_alive():
        raise RuntimeError(f"Unable to stop evaluation worker {process.pid}")
    process.close()


def _skipped_chunk(work_item, reason, started, exitcode):
    task_index, episode_start, episode_end = work_item
    return {
        "task_index": task_index,
        "episode_start": episode_start,
        "episode_end": episode_end,
        "episodes": episode_end - episode_start,
        "reason": reason,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "exitcode": exitcode,
    }


def _run_work_items_with_timeouts(
    context, work_items, num_workers, initargs, chunk_timeout, args, output_dir,
):
    results = []
    skipped_chunks = []
    task_suite = get_task_suite(args.task_suite)
    pending_items = iter(work_items)
    active = {}
    exhausted = False
    with tqdm(total=len(work_items), desc="Parallel JEPA 5 BPTT evaluation", unit="chunk") as progress:
        while not exhausted or active:
            while not exhausted and len(active) < num_workers:
                try:
                    work_item = next(pending_items)
                except StopIteration:
                    exhausted = True
                    break
                receive, send = context.Pipe(duplex=False)
                process = context.Process(
                    target=_evaluate_work_item_process,
                    args=(work_item, initargs, send),
                )
                process.start()
                send.close()
                active[process] = (work_item, receive, time.monotonic())

            made_progress = False
            for process in list(active):
                work_item, connection, started = active[process]
                result = None
                skipped = None
                if connection.poll():
                    try:
                        message = connection.recv()
                    except EOFError:
                        skipped = _skipped_chunk(
                            work_item, "worker_closed_pipe", started, process.exitcode,
                        )
                    else:
                        if message["status"] == "error":
                            for other_process, (other_item, other_connection, _) in active.items():
                                _close_process(other_process, other_connection, force=True)
                            raise RuntimeError(message["traceback"])
                        result = message["result"]
                elif not process.is_alive():
                    skipped = _skipped_chunk(
                        work_item, "worker_exited", started, process.exitcode,
                    )
                elif chunk_timeout > 0 and time.monotonic() - started >= chunk_timeout:
                    exitcode = process.exitcode
                    _close_process(process, connection, force=True)
                    skipped = _skipped_chunk(
                        work_item,
                        f"timeout_after_{chunk_timeout:g}s",
                        started,
                        exitcode,
                    )
                    active.pop(process)
                    connection = None

                if result is None and skipped is None:
                    continue
                if process in active:
                    _close_process(process, connection)
                    active.pop(process)

                task = task_suite.get_task(work_item[0])
                if result is not None:
                    results.append(result)
                    print(
                        f"{result['task_name']} episodes "
                        f"{result['episode_start']}:{result['episode_end']}: "
                        f"{result['successes']}/{result['episodes']}",
                        flush=True,
                    )
                else:
                    skipped["task_name"] = task.name
                    skipped_chunks.append(skipped)
                    print(
                        f"Skipped {task.name} episodes "
                        f"{skipped['episode_start']}:{skipped['episode_end']}: "
                        f"{skipped['reason']}",
                        flush=True,
                    )
                progress.update(1)
                made_progress = True
                _save_summary(
                    output_dir,
                    _make_summary(args, results, num_workers, False, skipped_chunks),
                )
            if active and not made_progress:
                time.sleep(0.2)
    return results, skipped_chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--task_suite", required=True,
                        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    parser.add_argument("--num_workers", type=int, default=20)
    parser.add_argument(
        "--chunk_timeout", type=float, default=600,
        help="Skip a work chunk after this many seconds; 0 disables the timeout",
    )
    parser.add_argument("--num_trials", type=int, default=50)
    parser.add_argument("--max_tasks", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--no_video", action="store_true")
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()
    if args.num_workers < 1:
        parser.error("--num_workers must be at least 1")
    if args.num_trials < 1:
        parser.error("--num_trials must be at least 1")
    if args.chunk_timeout < 0:
        parser.error("--chunk_timeout cannot be negative")

    # Fail before starting workers if the checkpoint and input dimensions disagree.
    config = OmegaConf.load(args.config)
    checkpoint = torch.load(args.checkpoint, map_location="meta", weights_only=True, mmap=True)
    validate_proprio_mode(config, checkpoint)
    args.use_proprio = config.model.use_proprio
    del checkpoint
    task_suite = get_task_suite(args.task_suite)
    task_count = task_suite.n_tasks if args.max_tasks <= 0 else min(args.max_tasks, task_suite.n_tasks)
    if task_count < 1:
        parser.error("--max_tasks must select at least one task")
    num_workers, work_items = _build_work_items(
        task_count, args.num_trials, args.num_workers
    )
    output_dir = Path(
        args.output_dir
        or Path(__file__).resolve().parent / "log" / "rollout_roll_jepa"
        / Path(args.checkpoint).parent.name / args.task_suite / Path(args.checkpoint).stem
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    context = mp.get_context("spawn")
    initargs = (
        args.config, args.checkpoint, args.task_suite, str(output_dir),
        args.max_steps, not args.no_video, args.seed,
    )
    results, skipped_chunks = _run_work_items_with_timeouts(
        context, work_items, num_workers, initargs,
        args.chunk_timeout, args, output_dir,
    )

    summary = _make_summary(
        args, results, num_workers, complete=True, skipped_chunks=skipped_chunks,
    )
    _save_summary(output_dir, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
