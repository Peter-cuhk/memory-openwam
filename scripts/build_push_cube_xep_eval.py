"""Eval sessions for cross-episode push_cube (memory-openwam docs/11, 2026-10-06).

Episode 1 of eval session j = gen/eval_ep1 episode j (standard binary-search expert, seed 200000+j, friction sampled
from the seed; never used in training). Episode 2 = closed-loop policy rollout with seed 300000+j and the SAME friction.
Writes eval/ep2_configs.json and eval/prior_map_{matched,none,mismatched}.json ({env episode_idx: latent .pt}):
mismatched pairs session j with an episode 1 whose best push speed is >= 4 of the 15 gears away.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/cpfs/workspace/memory-openwam/data/push_cube_xep")
EP1 = ROOT / "gen/eval_ep1/episode_data.zarr"
LAT = ROOT / "eval_latents"
FRICTIONS = np.array([0.005, 0.0055, 0.0061, 0.0067, 0.0073, 0.008, 0.0087, 0.0094, 0.0101, 0.0109, 0.0116, 0.0125,
                      0.0133, 0.0141, 0.015])  # GMP sampled_sliding_frictions (one per push speed gear)


def main() -> None:
    out = ROOT / "eval"
    out.mkdir(exist_ok=True)
    sessions = []
    for g in sorted(EP1.glob("episode_*"), key=lambda p: int(p.name.split("_")[1])):
        a = json.loads((g / ".zattrs").read_text())
        j = int(a["episode_config"]["episode_idx"])
        f = float(a["episode_config"]["sliding_friction"])
        lat = LAT / f"episode_{j}.pt"
        if not a.get("is_successful") or not lat.is_file():
            continue
        sessions.append((j, f, int(np.argmin(np.abs(FRICTIONS - f))), str(lat)))
    configs = [{"episode_idx": n, "seed": 300000 + j, "sliding_friction": f, "session": j} for n, (j, f, _, _) in enumerate(sessions)]
    matched = {n: lat for n, (_, _, _, lat) in enumerate(sessions)}
    mismatched = {}
    for n, (j, f, gear, _) in enumerate(sessions):
        cands = [(abs(m - n), m) for m, s in enumerate(sessions) if abs(s[2] - gear) >= 4]
        mismatched[n] = sessions[min(cands)[1]][3]
    (out / "ep2_configs.json").write_text(json.dumps(configs, indent=0))
    for name, mp in (("matched", matched), ("none", {}), ("mismatched", mismatched)):
        (out / f"prior_map_{name}.json").write_text(json.dumps({str(k): v for k, v in mp.items()}, indent=0))
    gears = [s[2] for s in sessions]
    print(f"{len(sessions)} eval sessions; gears {np.bincount(gears, minlength=15).tolist()}")


if __name__ == "__main__":
    main()
