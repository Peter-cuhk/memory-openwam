"""Normalization stats for the LFF SFT set in OpenWAM-α's ``native_delta_eef10`` representation.

Same format as ``OpenWAM-Alpha-Sim-LIBERO/normalization_stats.npy``: blocks ``eef`` (action) and ``eef_state``
(state) over every frame of the training set; rot6d dims 3:9 pinned to min -1 / max 1 / mean 0 / std 1 so
min-max passes them through (the reader also copies them raw).

  python scripts/compute_lff_stats.py <dataset_dir> <out.npy>
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openwam.dataloader.lff import REPRESENTATION, lff_action7_to_eef10, lff_state8_to_eef10  # noqa: E402

ROT6D = list(range(3, 9))


def block(values: np.ndarray, pool: str, semantics_key: str, semantics: str) -> dict:
    q = np.quantile(values, [0.01, 0.10, 0.50, 0.90, 0.99], axis=0)
    out = {
        "min": values.min(0), "max": values.max(0), "mean": values.mean(0), "std": values.std(0),
        "count": [int(values.shape[0])],
        "q01": q[0], "q10": q[1], "q50": q[2], "q90": q[3], "q99": q[4],
    }
    out["min"][ROT6D], out["max"][ROT6D], out["mean"][ROT6D], out["std"][ROT6D] = -1.0, 1.0, 0.0, 1.0
    out = {k: (np.asarray(v, np.float64).tolist() if k != "count" else v) for k, v in out.items()}
    out.update({
        "num_timesteps": int(values.shape[0]), "pool": pool,
        "gripper_convention": "minus1_closed_plus1_open", "representation": REPRESENTATION, semantics_key: semantics,
    })
    return out


def main(dataset_dir: str, out: str) -> None:
    root = Path(dataset_dir)
    info = json.loads((root / "meta" / "info.json").read_text())
    eps = [json.loads(l) for l in open(root / "meta" / "episodes.jsonl")]
    states, actions = [], []
    for ep in eps:
        i = int(ep["episode_index"])
        p = root / info["data_path"].format(episode_chunk=i // int(info["chunks_size"]), episode_index=i)
        df = pd.read_parquet(p, columns=["state", "actions"])
        states.append(np.stack(df["state"].to_numpy()))
        actions.append(np.stack(df["actions"].to_numpy()))
    s8, a7 = np.concatenate(states), np.concatenate(actions)
    print(f"{len(eps)} episodes, {len(s8)} frames")
    print("raw finger q0 range", s8[:, 6].min(), s8[:, 6].max(), " q1 range", s8[:, 7].min(), s8[:, 7].max())
    print("raw gripper action values", np.unique(np.round(a7[:, 6], 3))[:10])
    a10, s10 = lff_action7_to_eef10(a7), lff_state8_to_eef10(s8)
    stats = {
        "eef": block(a10, "action_only", "action_semantics", "LFF OSC delta command (normalized), gripper flipped to +1 open"),
        "eef_state": block(s10, "state_only", "state_semantics", "achieved EEF pose, gripper open-scale from finger qpos"),
    }
    for k, b in stats.items():
        print(k, "min", np.round(b["min"], 4).tolist())
        print(k, "max", np.round(b["max"], 4).tolist())
        print(k, "q01", np.round(b["q01"], 4).tolist())
        print(k, "q99", np.round(b["q99"], 4).tolist())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.save(out, stats, allow_pickle=True)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
