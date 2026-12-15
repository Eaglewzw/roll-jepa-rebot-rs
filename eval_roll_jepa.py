import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from utils.training import set_seed, validate_proprio_mode
from models.policy import create_jepa_model
from utils.image_preprocess_roll_jepa import prepare_libero_rgb_uint8, rotate_libero_rgb
from utils.libero_env_roll_jepa import (
    SIM_CAMERA_KEYS,
    create_libero_env,
    get_libero_dummy_action,
    get_libero_proprio,
    get_task_suite,
)
from utils.video_utils_roll_jepa import save_rollout_video


MAX_STEPS = {
    "libero_spatial": 240,
    "libero_object": 300,
    "libero_goal": 320,
    "libero_10": 540,
}


class LiberoJEPA5BPTTEvaluator:
    def __init__(self, config_path, checkpoint_path, task_suite_name, seed):
        self.config = OmegaConf.load(config_path)
        self.task_suite_name = task_suite_name
        self.task_suite = get_task_suite(task_suite_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.checkpoint_path = Path(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        validate_proprio_mode(self.config, checkpoint)
        self.task_names = list(checkpoint["task_names"])
        self.model = create_jepa_model(
            self.config, self.task_names, self.config.dataset.norm_stats_path
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device, torch.float32)
        self.model.eval()
        self.image_size = tuple(self.config.dataset.image_size)
        self.camera_names = tuple(self.config.dataset.camera_names)
        self.output_dir = (Path(__file__).resolve().parent / "log" / "rollout_roll_jepa"
                           / self.checkpoint_path.parent.name / task_suite_name / self.checkpoint_path.stem)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _observation_to_batch(self, obs, task_id):
        images = np.stack([
            prepare_libero_rgb_uint8(
                obs[SIM_CAMERA_KEYS[camera]], camera, self.image_size, rotate=True
            )
            for camera in self.camera_names
        ])
        pixel_values = torch.from_numpy(images).unsqueeze(0).to(self.device)
        state = None
        if self.model.use_proprio:
            state = torch.from_numpy(get_libero_proprio(obs)).reshape(1, 1, -1).to(self.device)
        task_ids = torch.tensor([task_id], dtype=torch.long, device=self.device)
        return pixel_values, state, task_ids

    def _predict_actions(self, obs, task_id):
        pixel_values, state, task_ids = self._observation_to_batch(obs, task_id)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            prediction = self.model(pixel_values, state, task_ids)
            actions = self.model.denormalize_action(prediction["action"])[0].cpu().numpy()
        return actions

    def run_episode(self, env, task_id, initial_state, max_steps, *, save_video=True):
        env.seed(0)
        env.reset()
        obs = env.set_init_state(initial_state)
        action_queue = deque()
        replay_images = []
        success = False
        for step in range(max_steps + 10):
            if step < 10:
                obs, _, _, _ = env.step(get_libero_dummy_action())
                continue
            if save_video:
                replay_images.append(rotate_libero_rgb(obs["agentview_image"], "agentview"))
            if not action_queue:
                actions = self._predict_actions(obs, task_id)
                horizon = self.config.inference.action_execution_horizon
                action_queue.extend(actions[:horizon])
            action = action_queue.popleft().copy()
            if self.config.inference.binarize_gripper:
                action[-1] = 1.0 if action[-1] > 0.0 else -1.0
            else:
                action[-1] = np.clip(action[-1], -1.0, 1.0)
            obs, _, done, _ = env.step(action.tolist())
            if done:
                success = True
                break
        return success, replay_images

    def evaluate(self, num_trials, max_tasks, max_steps, save_video):
        results = {}
        total_episodes = 0
        total_successes = 0
        task_count = self.task_suite.n_tasks if max_tasks <= 0 else min(max_tasks, self.task_suite.n_tasks)
        for task_index in range(task_count):
            task = self.task_suite.get_task(task_index)
            if task.name not in self.task_names:
                raise KeyError(f"Task {task.name} was not present during training")
            model_task_id = self.task_names.index(task.name)
            env, task_description = create_libero_env(
                task, resolution=self.config.inference.get("render_resolution", self.config.dataset.image_size[0])
            )
            initial_states = self.task_suite.get_task_init_states(task_index)
            successes = 0
            try:
                for episode in tqdm(range(num_trials), desc=task.name):
                    success, images = self.run_episode(
                        env,
                        model_task_id,
                        initial_states[episode],
                        max_steps or MAX_STEPS[self.task_suite_name],
                        save_video=save_video,
                    )
                    successes += int(success)
                    total_episodes += 1
                    total_successes += int(success)
                    if save_video:
                        save_rollout_video(
                            images,
                            self.output_dir
                            / f"{task.name}_episode_{episode:03d}_{'success' if success else 'failure'}.mp4",
                        )
            finally:
                env.close()
            results[task.name] = {
                "task_description": task_description,
                "successes": successes,
                "episodes": num_trials,
                "success_rate": successes / num_trials,
            }
            print(f"{task.name}: {successes}/{num_trials}")

        summary = {
            "task_suite": self.task_suite_name,
            "checkpoint": str(self.checkpoint_path),
            "use_proprio": self.model.use_proprio,
            "total_episodes": total_episodes,
            "total_successes": total_successes,
            "success_rate": total_successes / max(total_episodes, 1),
            "tasks": results,
        }
        with open(self.output_dir / "success_rates.json", "w", encoding="utf-8") as file:
            json.dump(summary, file, ensure_ascii=False, indent=2)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--task_suite", required=True,
                        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    parser.add_argument("--num_trials", type=int, default=50)
    parser.add_argument("--max_tasks", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--no_video", action="store_true")
    args = parser.parse_args()
    set_seed(args.seed)
    evaluator = LiberoJEPA5BPTTEvaluator(
        args.config, args.checkpoint, args.task_suite, args.seed
    )
    evaluator.evaluate(args.num_trials, args.max_tasks, args.max_steps, not args.no_video)


if __name__ == "__main__":
    main()
