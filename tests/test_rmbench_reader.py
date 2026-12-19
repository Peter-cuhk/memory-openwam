"""RMBench memory reader: latent-aligned windows, memory slots, cache slicing (synthetic RoboTwin HDF5)."""

import json

import cv2
import h5py
import numpy as np
import pytest
import torch

from openwam.dataloader.rmbench import MultiTaskRMBenchDataset, memory_times

CAMS = ("head_camera", "left_camera", "right_camera")


def _write_episode(path, T, seed):
    rng = np.random.default_rng(seed)
    with h5py.File(path, "w") as f:
        for cam in CAMS:
            frames = []
            for t in range(T):
                img = np.full((48, 64, 3), t % 256, np.uint8)
                frames.append(cv2.imencode(".jpg", img)[1].tobytes())
            # RoboTwin stores zero-padded fixed-length JPEG bytes (|S<max>)
            f[f"observation/{cam}/rgb"] = np.array(frames, dtype=f"S{max(len(b) for b in frames)}")
        for arm in ("left", "right"):
            pose = np.zeros((T, 7))
            pose[:, :3] = rng.normal(size=(T, 3))
            pose[:, 6] = 1.0  # quat xyzw identity
            f[f"endpose/{arm}_endpose"] = pose
            f[f"endpose/{arm}_gripper"] = rng.uniform(size=T)
        f["joint_action/vector"] = rng.normal(size=(T, 14))


@pytest.fixture()
def view(tmp_path):
    lengths = {"task_a": [100, 70], "task_b": [40]}
    for task, lens in lengths.items():
        root = tmp_path / task / "aloha-agilex_clean_50"
        (root / "data").mkdir(parents=True)
        (root / "instructions").mkdir()
        for i, T in enumerate(lens):
            _write_episode(root / "data" / f"episode{i}.hdf5", T, seed=i)
            (root / "instructions" / f"episode{i}.json").write_text(json.dumps({"seen": [f"do {task}"]}))
    return tmp_path, lengths


def _ds(view_dir, **kw):
    args = dict(
        dataset_dir=str(view_dir), embodiment="aloha-agilex", variant="clean_50", tasks=["task_a", "task_b"],
        action_mode="eef", normalize_mode=None, num_frames=33, height=64, width=64, video_stride=4,
        window_stride=16, multiview=True, camera_layout=list(CAMS), unify_action=True,
        unify_action_map=["0-9", "34-43"], memory_enabled=True, memory_max_latents=3,
    )
    args.update(kw)
    return MultiTaskRMBenchDataset(**args)


def test_memory_times_truncation():
    assert memory_times(0, 4) == [0]
    assert memory_times(3, 4) == [0, 1, 2, 3]
    assert memory_times(6, 4) == [0, 4, 5, 6]


def test_windows_on_latent_boundaries_and_history(view):
    view_dir, lengths = view
    ds = _ds(view_dir)
    # train split: starts 0, 16, ... up to T-2
    expected = sum(len(range(0, T - 1, 16)) for lens in lengths.values() for T in lens)
    assert len(ds) == expected
    for i in range(len(ds)):
        s = ds[i]
        c = s["start_frame"] // 16
        assert s["start_frame"] % 16 == 0
        assert s["memory_context_index"] == c
        assert s["memory_times"] == memory_times(c, 3)
        hist = s["memory_video"]
        assert len(hist) == 4 * c + 1
        # the last history frame is the window's clean frame s_{4c} (raw step 16c)
        assert np.array_equal(np.asarray(hist[-1]), np.asarray(s["video"][0]))
        assert s["action"].shape == (32, 80)


def test_cache_slicing(view, tmp_path_factory):
    view_dir, lengths = view
    cache = tmp_path_factory.mktemp("cache")
    for task, lens in lengths.items():
        (cache / task).mkdir()
        for i, T in enumerate(lens):
            n_lat = ((T - 1) // 4) // 4 + 1
            lat = torch.arange(n_lat, dtype=torch.float32).view(1, n_lat, 1, 1).expand(2, n_lat, 3, 3).contiguous()
            torch.save(lat, cache / task / f"episode{i}.pt")
    ds = _ds(view_dir, memory_latent_cache_dir=str(cache))
    for i in range(len(ds)):
        s = ds[i]
        c = s["memory_context_index"]
        lat = s["memory_latents"]
        assert lat.shape[1] == c + 1
        assert torch.equal(lat[0, :, 0, 0], torch.arange(c + 1, dtype=torch.float32))
        assert "memory_video" not in s


def test_missing_cache_raises(view, tmp_path_factory):
    view_dir, _ = view
    ds = _ds(view_dir, memory_latent_cache_dir=str(tmp_path_factory.mktemp("empty")))
    with pytest.raises(FileNotFoundError):
        ds[0]


def test_history_frames_for_cache_script(view):
    view_dir, lengths = view
    ds = _ds(view_dir, memory_enabled=False)
    for task, sub in ds.iter_task_datasets():
        for e, T in enumerate(lengths[task]):
            assert len(sub.episode_history_frames(e)) == (T - 1) // 4 + 1
