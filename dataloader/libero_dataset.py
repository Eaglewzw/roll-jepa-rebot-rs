from collections import OrderedDict
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from utils.image_preprocess_roll_jepa import decode_rgb_png, prepare_libero_rgb_uint8


def _apply_color_jitter_no_hue(chw_uint8, b_factor, c_factor, s_factor):
    """Apply brightness/contrast/saturation jitter in RGB space without altering hue."""
    img = chw_uint8.astype(np.float32)
    if b_factor != 1.0:
        img = img * b_factor
    if c_factor != 1.0:
        mean = img.mean(axis=(1, 2), keepdims=True)
        img = (img - mean) * c_factor + mean
    if s_factor != 1.0:
        gray = 0.299 * img[0:1] + 0.587 * img[1:2] + 0.114 * img[2:3]
        img = gray + (img - gray) * s_factor
    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def _apply_affine_chw(chw_uint8, matrix):
    hwc = np.ascontiguousarray(chw_uint8.transpose(1, 2, 0))
    height, width = hwc.shape[:2]
    warped = cv2.warpAffine(
        hwc,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return np.ascontiguousarray(warped.transpose(2, 0, 1))


class LiberoJEPAProprioActionDataset(Dataset):
    def __init__(self, dataset_dir, camera_names, image_size=(224, 224),
                 action_chunk_size=8, data_mode="clean",
                 hdf5_cache_size=8, use_proprio=True, augmentation=None):
        self.dataset_dir = Path(dataset_dir)
        self.camera_names = tuple(camera_names)
        self.image_size = tuple(image_size)
        self.action_chunk_size = action_chunk_size
        self.data_mode = data_mode
        self.hdf5_cache_size = hdf5_cache_size
        self.use_proprio = use_proprio
        self.augmentation = dict(augmentation) if (augmentation and data_mode == "clean") else None
        self.main_camera_index = (
            self.camera_names.index("main") if "main" in self.camera_names else None
        )
        self.wrist_camera_index = (
            self.camera_names.index("wrist") if "wrist" in self.camera_names else None
        )
        self.file_cache = OrderedDict()
        self.episodes = []
        self.task_names = []
        self.task_to_id = {}

        split_name = f"demo_{data_mode}"
        task_dirs = sorted(path for path in self.dataset_dir.iterdir() if path.is_dir())
        for task_dir in task_dirs:
            files = sorted((task_dir / split_name / "data").glob("*.hdf5"))
            if not files:
                continue
            task_id = len(self.task_names)
            self.task_names.append(task_dir.name)
            self.task_to_id[task_dir.name] = task_id
            for path in files:
                with h5py.File(path, "r") as file:
                    length = file["action"].shape[0]
                if length >= 2:
                    self.episodes.append((path, task_id, length))

        if not self.episodes:
            raise ValueError(f"No episodes found under {self.dataset_dir}")
        lengths = np.array([episode[2] for episode in self.episodes], dtype=np.int64)
        self.episode_ends = np.cumsum(lengths)
        self.episode_starts = self.episode_ends - lengths

    def __len__(self):
        return int(self.episode_ends[-1])

    def _locate(self, index):
        episode_index = int(np.searchsorted(self.episode_ends, index, side="right"))
        anchor = index - int(self.episode_starts[episode_index])
        return self.episodes[episode_index], anchor

    @staticmethod
    def _read_indices(dataset, indices):
        unique, inverse = np.unique(np.asarray(indices, dtype=np.int64), return_inverse=True)
        return dataset[unique][inverse]

    def _read_image(self, file, camera, index):
        buffer = file["observation"][camera]["rgb"][index]
        if isinstance(buffer, np.ndarray) and buffer.ndim == 3:
            if buffer.dtype != np.uint8 or buffer.shape[2] != 3:
                raise ValueError(f"Expected HWC uint8 RGB image, got {buffer.shape} {buffer.dtype}")
            rgb = buffer
        else:
            rgb = decode_rgb_png(buffer)
        return prepare_libero_rgb_uint8(rgb, camera, self.image_size)

    def _get_file(self, path):
        if self.hdf5_cache_size <= 0:
            return h5py.File(path, "r")
        if path in self.file_cache:
            self.file_cache.move_to_end(path)
            return self.file_cache[path]
        file = h5py.File(path, "r")
        self.file_cache[path] = file
        if len(self.file_cache) > self.hdf5_cache_size:
            _, oldest = self.file_cache.popitem(last=False)
            oldest.close()
        return file

    def close(self):
        for file in self.file_cache.values():
            file.close()
        self.file_cache.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _action_indices(self, anchor, length):
        indices = np.arange(anchor, anchor + self.action_chunk_size)
        mask = indices < length
        return np.clip(indices, 0, length - 1), mask

    def _apply_pair_augmentation(self, pixel_values, future_pixel_values):
        aug = self.augmentation
        if not aug:
            return pixel_values, future_pixel_values

        drop_main = False
        drop_wrist = False
        main_idx = self.main_camera_index
        wrist_idx = self.wrist_camera_index
        p_drop_main = float(aug.get("main_camera_dropout", 0.0)) if main_idx is not None else 0.0
        p_drop_wrist = float(aug.get("wrist_camera_dropout", 0.0)) if wrist_idx is not None else 0.0
        if p_drop_main > 0.0 or p_drop_wrist > 0.0:
            u = float(np.random.rand())
            if u < p_drop_main:
                drop_main = True
                pixel_values[main_idx] = 0
                future_pixel_values[main_idx] = 0
            elif u < p_drop_main + p_drop_wrist:
                drop_wrist = True
                pixel_values[wrist_idx] = 0
                future_pixel_values[wrist_idx] = 0

        if main_idx is not None and not drop_main:
            max_trans = float(aug.get("main_affine_translate", 0.0))
            max_rot = float(aug.get("main_affine_rotate_deg", 0.0))
            if max_trans > 0.0 or max_rot > 0.0:
                height, width = pixel_values.shape[2], pixel_values.shape[3]
                angle = float(np.random.uniform(-max_rot, max_rot)) if max_rot > 0.0 else 0.0
                tx = float(np.random.uniform(-max_trans, max_trans) * width) if max_trans > 0.0 else 0.0
                ty = float(np.random.uniform(-max_trans, max_trans) * height) if max_trans > 0.0 else 0.0
                matrix = cv2.getRotationMatrix2D((width * 0.5, height * 0.5), angle, 1.0)
                matrix[0, 2] += tx
                matrix[1, 2] += ty
                pixel_values[main_idx] = _apply_affine_chw(pixel_values[main_idx], matrix)
                future_pixel_values[main_idx] = _apply_affine_chw(
                    future_pixel_values[main_idx], matrix
                )

        jb = float(aug.get("color_jitter_brightness", 0.0))
        jc = float(aug.get("color_jitter_contrast", 0.0))
        js = float(aug.get("color_jitter_saturation", 0.0))
        if jb > 0.0 or jc > 0.0 or js > 0.0:
            b_factor = float(np.random.uniform(max(0.0, 1.0 - jb), 1.0 + jb)) if jb > 0.0 else 1.0
            c_factor = float(np.random.uniform(max(0.0, 1.0 - jc), 1.0 + jc)) if jc > 0.0 else 1.0
            s_factor = float(np.random.uniform(max(0.0, 1.0 - js), 1.0 + js)) if js > 0.0 else 1.0
            for cam_idx in range(pixel_values.shape[0]):
                if (drop_main and cam_idx == main_idx) or (drop_wrist and cam_idx == wrist_idx):
                    continue
                pixel_values[cam_idx] = _apply_color_jitter_no_hue(
                    pixel_values[cam_idx], b_factor, c_factor, s_factor
                )
                future_pixel_values[cam_idx] = _apply_color_jitter_no_hue(
                    future_pixel_values[cam_idx], b_factor, c_factor, s_factor
                )

        return pixel_values, future_pixel_values

    def __getitem__(self, index):
        (path, task_id, length), anchor = self._locate(index)
        action_indices, action_mask = self._action_indices(anchor, length)
        next_indices, next_mask = self._action_indices(
            anchor + self.action_chunk_size, length
        )
        future_anchor = min(anchor + self.action_chunk_size, length - 1)
        future_observation_mask = anchor + self.action_chunk_size < length
        file = self._get_file(path)

        actions = self._read_indices(file["action"], action_indices).astype(np.float32)
        next_actions = self._read_indices(file["action"], next_indices).astype(np.float32)
        actions *= action_mask[:, None].astype(np.float32)
        next_actions *= next_mask[:, None].astype(np.float32)
        poses = {}
        if self.use_proprio:
            proprio = file["proprio"]
            for key, frame in (("state", anchor), ("future_state", future_anchor)):
                poses[key] = torch.from_numpy(proprio[frame, :7].astype(np.float32)).unsqueeze(0)
        pixel_values = np.stack([
            self._read_image(file, camera, anchor) for camera in self.camera_names
        ])
        future_pixel_values = np.stack([
            self._read_image(file, camera, future_anchor) for camera in self.camera_names
        ])
        if self.hdf5_cache_size <= 0:
            file.close()

        if self.augmentation:
            pixel_values, future_pixel_values = self._apply_pair_augmentation(
                pixel_values, future_pixel_values
            )

        return {
            "pixel_values": torch.from_numpy(pixel_values),
            "future_pixel_values": torch.from_numpy(future_pixel_values),
            "future_observation_mask": torch.tensor(future_observation_mask, dtype=torch.bool),
            **poses,
            "action_sequence": torch.from_numpy(actions),
            "action_mask": torch.from_numpy(action_mask),
            "next_action_sequence": torch.from_numpy(next_actions),
            "next_action_mask": torch.from_numpy(next_mask),
            "task_id": torch.tensor(task_id, dtype=torch.long),
        }


class LiberoJointJEPAProprioDataset(Dataset):
    def __init__(self, dataset_dirs, task_suites, camera_names, image_size=(224, 224),
                 action_chunk_size=8, data_mode="clean", hdf5_cache_size=8, use_proprio=True,
                 augmentation=None):
        self.task_suites = tuple(task_suites)
        self.datasets = []
        self.task_names = []
        self.task_to_id = {}
        self.episodes = []
        for suite in self.task_suites:
            dataset = LiberoJEPAProprioActionDataset(
                dataset_dir=dataset_dirs[suite],
                camera_names=camera_names,
                image_size=image_size,
                action_chunk_size=action_chunk_size,
                data_mode=data_mode,
                hdf5_cache_size=hdf5_cache_size,
                use_proprio=use_proprio,
                augmentation=augmentation,
            )
            local_to_global = {}
            for local_id, task_name in enumerate(dataset.task_names):
                if task_name in self.task_to_id:
                    raise ValueError(f"Duplicate task name across suites: {task_name}")
                global_id = len(self.task_names)
                self.task_names.append(task_name)
                self.task_to_id[task_name] = global_id
                local_to_global[local_id] = global_id
            for path, local_id, length in dataset.episodes:
                self.episodes.append((path, local_to_global[local_id], length))
            self.datasets.append(dataset)
        self.cumulative_sizes = np.cumsum([len(dataset) for dataset in self.datasets])

    def __len__(self):
        return int(self.cumulative_sizes[-1])

    def __getitem__(self, index):
        suite_index = int(np.searchsorted(self.cumulative_sizes, index, side="right"))
        previous_size = 0 if suite_index == 0 else int(self.cumulative_sizes[suite_index - 1])
        local_index = index - previous_size
        dataset = self.datasets[suite_index]
        sample = dataset[local_index]
        local_task_id = int(sample["task_id"])
        task_name = dataset.task_names[local_task_id]
        sample["task_id"] = torch.tensor(self.task_to_id[task_name], dtype=torch.long)
        return sample

    def close(self):
        for dataset in self.datasets:
            dataset.close()


def create_jepa_dataset(config):
    return LiberoJointJEPAProprioDataset(
        dataset_dirs=config.dataset.dataset_dirs,
        task_suites=list(config.dataset.task_suites),
        camera_names=list(config.dataset.camera_names),
        image_size=tuple(config.dataset.image_size),
        action_chunk_size=config.common.action_chunk_size,
        data_mode=config.dataset.data_mode,
        use_proprio=config.model.use_proprio,
        hdf5_cache_size=config.system.get("hdf5_cache_size", 8),
        augmentation=config.dataset.get("augmentation", None),
    )


def collate_fn(batch):
    return default_collate(batch)


__all__ = ["LiberoJointJEPAProprioDataset", "collate_fn", "create_jepa_dataset"]
