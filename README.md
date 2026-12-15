# Roll-JEPA

**One policy for 40 LIBERO tasks · 96.7% success · ~20M parameters at inference**

Roll-JEPA learns a manipulation policy by predicting both expert actions and their consequences in a learned visual representation. We jointly train one policy on LIBERO-Goal, LIBERO-Spatial, LIBERO-Object and LIBERO-Long. At inference, the policy uses a single wrist-camera image, the end-effector pose and a task ID.

## What makes Roll-JEPA work?

- **A trainable visual encoder.** A joint-embedding predictive architecture (JEPA) uses the same encoder for current and future observations. The future representation receives gradients through the prediction loss. Both branches share weights, with no separate EMA target or stop-gradient operation.
- **Action supervision helps prevent collapse.** The shared action head predicts expert actions at both ends of each training window. Gradients from both action losses encourage the encoder to preserve visual distinctions that matter for control. Roll-JEPA needs no dedicated anti-collapse loss such as SIGReg or VICReg and no explicit feature-difference targets.
- **Multi-step latent prediction.** A small MLP repeatedly predicts the next latent from the preceding latent and a short group of expert actions. Backpropagation through time (BPTT) trains the full sequence using a single target at the final step. In our LIBERO experiments, four updates with four actions each performed better than two updates with eight actions or eight updates with two actions.
- **A compact policy.** The ResNet-18 encoder, attention adapter, task embedding and MLP action head use **19.88M parameters** at inference. The training-only predictor and its action projection bring the full model to **23.18M**. The policy skips latent rollout at inference.

## LIBERO results

The same checkpoint was evaluated on all 40 tasks, with 50 trials per task. Each suite contributes 500 trials.

| Suite | Configuration key | Tasks | Successes / trials | Success rate |
| --- | --- | ---: | ---: | ---: |
| LIBERO-Goal | `libero_goal` | 10 | 488 / 500 | 97.6% |
| LIBERO-Spatial | `libero_spatial` | 10 | 493 / 500 | 98.6% |
| LIBERO-Object | `libero_object` | 10 | 493 / 500 | 98.6% |
| LIBERO-Long | `libero_10` | 10 | 460 / 500 | 92.0% |
| **Overall** | | **40** | **1,934 / 2,000** | **96.7%** |

The reported run used `configs/libero_unfreeze30_roll_jepa.yaml`, seed 8 and the **epoch 44** checkpoint. The adapter and both heads train from the start. The pretrained ResNet-18 backbone is fixed for epochs 1–29 and fine-tuned from epoch 30 onward. To train the backbone from the first update, set `model.vision_encoder.unfreeze_epoch` to `1`. This changes the training schedule. The default `configs/libero_roll_jepa.yaml` uses a different schedule and learning rate.

## Data preparation

Download the following six archives from [Roll-JEPA on ModelScope](https://modelscope.cn/models/yangfan97/roll_jepa_libero/files).

| Archive | Contents |
| --- | --- |
| `LIBERO-master.zip` | LIBERO checkout, task definitions and assets |
| `libero_goal.zip`, `libero_spatial.zip`, `libero_object.zip`, `libero_10.zip` | Original HDF5 demonstrations for the four suites |
| `libero_render_support.zip` | Rendering scripts, verification tools and a separate rendering README |

**Follow the README inside `libero_render_support.zip` to regenerate the training data.** The training loader expects the converted, pre-action 224 × 224 episodes. The original demonstration files have a different layout and observation timing.

### Match the simulator versions

The reference data were rendered using **MuJoCo 3.3.7** and **robosuite 1.4.1**. Changing MuJoCo versions can change the simulated trajectories and rendered observations. Use the same versions, LIBERO checkout, assets and camera conventions for rendering and evaluation. If the simulator or preprocessing changes, render into a fresh directory to avoid mixing incompatible episodes.

The bundled LIBERO requirements file lists robosuite 1.4.0 and Gym 0.25.2. The reference conversion used **robosuite 1.4.1 and Gym 0.26.2**. Check the installed versions after setting up LIBERO.

### Restore each frame from its recorded state

Load each demonstration's scene XML once. For every time step `t`, restore `states[t]`, render the image and read the robot pose **before** executing `actions[t]`. Pair that observation with the recorded action.

```python
# Conceptual rendering loop after loading this demonstration's scene XML.
for state, action in zip(states, actions):
    observation = env.set_init_state(state)
    # Save the cameras and pose from this observation alongside action.
```

Replaying all actions sequentially from the first frame can accumulate numerical errors. Even a small change in contact timing can alter the final object pose enough for a successful demonstration to fail the simulator's success check. Restoring each recorded state independently avoids carrying that error into the next frame. The renderer never calls `env.step()` to generate training images.

The final saved state precedes the last action. In the reference conversion, 14 demonstrations did not yet satisfy the task condition at that point, although all 14 had a final recorded reward of 1. Keep these demonstrations. This diagnostic is separate from the policy success rate above.

### Render and verify

Use the rendering toolkit's environment instructions. The following example assumes a Bash shell with the six archives in the current directory. Allow at least 40 GiB of additional space for rendered data. Keep the exported variables in the same shell for evaluation.

```bash
export BASE="$PWD"
export LIBERO_HOME="$BASE/LIBERO-master"
export LIBERO_RAW_DIR="$BASE/libero_dataset_original"
export DATA224="$BASE/libero_dataset_hdf5_224"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

unzip -q LIBERO-master.zip -d "$BASE"
for suite in libero_goal libero_spatial libero_object libero_10; do
    unzip -q "$suite.zip" -d "$LIBERO_RAW_DIR"
done
unzip -q libero_render_support.zip -d "$DATA224"
export PYTHONPATH="$LIBERO_HOME${PYTHONPATH:+:$PYTHONPATH}"

cd "$DATA224"
export LIBERO_CONFIG_PATH="$DATA224/libero_config"
if [ -f configure_libero.py ]; then
    python -B configure_libero.py
else
    # Initialize a fresh configuration for the original toolkit.
    python -B - <<'PY'
import os
from pathlib import Path
import yaml

root = Path(os.environ["LIBERO_HOME"]) / "libero" / "libero"
cfg = Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
cfg.parent.mkdir(exist_ok=True)
paths = dict(benchmark_root=str(root), assets=str(root / "assets"),
             bddl_files=str(root / "bddl_files"), init_states=str(root / "init_files"),
             datasets=os.environ["LIBERO_RAW_DIR"])
if cfg.exists() and yaml.safe_load(cfg.read_text()) != paths:
    raise SystemExit("Choose a fresh LIBERO_CONFIG_PATH before continuing.")
if not cfg.exists():
    cfg.write_text(yaml.safe_dump(paths))
PY
fi
python -B -u render_224.py --workers 2
python -B -u verify_224.py
python -B -u check_224.py cameras
python -B -u check_224.py loader
```

The full conversion produces **2,000 demonstrations, 338,575 time steps and 677,150 RGB images**. Each rendered episode follows `$DATA224/<suite>_hdf5_224/<task>/demo_clean/data/episode_XXXXX.hdf5`. Both cameras are stored. The external view is rotated 180° during conversion and the wrist view retains its original orientation. **Do not rotate either view after decoding.** The reported policy uses only `robot0_eye_in_hand` and the first seven values of `proprio` (position and quaternion).

## Train and evaluate

Run the commands below from the **Roll-JEPA source directory** containing `train_roll_jepa.py`. Keep the data paths exported above. Use a compatible PyTorch and torchvision pair with CUDA support, plus the simulator dependencies listed in the rendering README. The training scripts also import OmegaConf, tqdm, h5py, NumPy, OpenCV and imageio. The pretrained backbone uses torchvision's default ResNet-18 weights. Cache these weights first if training offline.

### 1. Create a machine-local training configuration

The following snippet replaces dataset and normalization paths in a local copy. It leaves the reference YAML unchanged.

```bash
export PYTHON_BIN="$(command -v python)"
export CONFIG_PATH="configs/roll_jepa_local.yaml"
export RUN_NAME="roll_jepa_40tasks"
python - <<'PY'
import os
from pathlib import Path
from omegaconf import OmegaConf

root = Path(os.environ["DATA224"]).resolve()
cfg = OmegaConf.load("configs/libero_unfreeze30_roll_jepa.yaml")
for suite in cfg.dataset.task_suites:
    folder = root / f"{suite}_hdf5_224"
    episodes = list(folder.glob("*/demo_clean/data/*.hdf5"))
    if len(episodes) != 500:
        raise RuntimeError(f"Expected 500 episodes in {folder}, found {len(episodes)}")
    cfg.dataset.dataset_dirs[suite] = str(folder)
cfg.dataset.norm_stats_path = str(root / "libero_all_stats_proprio7.json")
OmegaConf.save(cfg, os.environ["CONFIG_PATH"])
PY
python scripts/calculate_joint_stats_roll_jepa.py --config "$CONFIG_PATH"
```

### 2. Train jointly and evaluate epoch 44

```bash
EVAL_WORKERS=2 NUM_TRIALS=50 SEED=8 bash scripts/train_eval_roll_jepa.sh 44
```

The wrapper trains for the configured 45 epochs and evaluates the selected checkpoint on all four suites. The argument `44` selects the evaluation checkpoint. Increase `EVAL_WORKERS` if GPU memory permits. The training script defaults to seed 8. The wrapper's `SEED` variable controls evaluation.

| Reference setting | Value |
| --- | --- |
| Visual input | One 224 × 224 wrist RGB image |
| Encoder and adapter | Pretrained ResNet-18, three attention layers, one learned query, 384-dimensional output |
| Action head and predictor | Separate MLPs with three hidden layers of width 1,024 |
| Dropout | 0.08 in the action head, 0 in the adapter and predictor |
| Batch size / epochs | 192 / 45 |
| Optimizer | AdamW, FP32 parameters and optimizer states, BF16 autocast where supported |
| Learning rate | 1,000 warmup steps to 1e-4, then cosine decay to 4e-5 |
| Prediction / execution horizon | Predict 16 actions, execute the first 9, then replan |

### 3. Evaluate an existing run

```bash
SKIP_TRAIN=1 EVAL_WORKERS=2 NUM_TRIALS=50 SEED=8 bash scripts/train_eval_roll_jepa.sh 44
```

The wrapper reads `checkpoints/$RUN_NAME/config_roll_jepa.yaml` and `checkpoint_epoch_44.pt` from the same run directory. Keep the corresponding normalization file accessible. Find each suite's `success_rates.json` under `log/rollout_roll_jepa/$RUN_NAME/<suite>/checkpoint_epoch_44/`. Check that `complete` is true, `total_episodes` is 500 and `total_skipped_episodes` is zero for every suite before aggregating results.

## How the rollout is trained

Let $h = nk$, where $n$ is the number of predictor updates and $k$ is the number of expert actions per update. Starting from the current encoding $z_t$, the same predictor processes consecutive groups of actions.

$$
\hat z_t = z_t, \qquad
\hat z_{t+(i+1)k} =
g_\theta\!\left(\hat z_{t+ik}, a_{t+ik:t+(i+1)k-1}\right),
\quad i=0,\ldots,n-1.
$$

Only the final prediction is matched to the encoded future observation. The shared action head receives the observed latent, task embedding and pose at each endpoint. With the reference weights, the objective is

$$
\mathcal L =
\mathcal L_{\mathrm{act}}(t)
+ \mathcal L_{\mathrm{act}}(t+h)
+ \operatorname{MSE}(\hat z_{t+h},z_{t+h}).
$$

The two action terms use masked L1 regression on normalized expert action chunks. The latent loss ignores samples without a valid future observation. Gradients flow through every predictor update and into the shared trainable encoder. During deployment, the action head predicts directly from the current inputs.

When changing the horizon, keep `common.action_chunk_size` equal to `model.future_feature_bptt.steps` multiplied by `model.future_feature_bptt.action_chunk_size`. The execution horizon is controlled separately by `inference.action_execution_horizon`.

## Code guide

| File | Purpose |
| --- | --- |
| [models/vision_encoder.py](models/vision_encoder.py) | ResNet-18 features and learned-query adapter |
| [models/policy.py](models/policy.py) | Action prediction and recurrent latent rollout |
| [models/losses.py](models/losses.py) | Masked action and latent losses |
| [dataloader/libero_dataset.py](dataloader/libero_dataset.py) | Endpoint sampling, padding and masks |
| [train_roll_jepa.py](train_roll_jepa.py) | Optimization, backbone schedule and checkpointing |
| [eval_parallel_roll_jepa.py](eval_parallel_roll_jepa.py) | Parallel evaluation and per-task results |
