"""Merged zarr view + latent-cache dir for cross-episode push_cube (memory-openwam docs/11, 2026-10-06).

view/episode_data.zarr/episode_<i>        -> original MemMimic episode i            (i < 500; session i, episode 1)
view/episode_data.zarr/episode_<1000+i>   -> generated known-friction episode i      (session i, episode 2)
view/prior_map.json                       {"1000+i": i}
--with-wrong-prior -> view_v2/, also episode_<2000+i> = session i's wrong-prior episode 2 (friction of another
                      episode; the expert first pushes at episode i's gear, then bisects), prior = episode i
view/openwam_normalization_stats*.npy     -> the original dataset's files (E12 statistics)
latents/episode_<i>.pt                    -> cache/push_cube_latents/episode_<i>.pt  (episode-2 latents are written
                                             here by scripts/precompute_memmimic_latents.py over the view)
Only generated episodes that finished (have .zattrs) are linked; their friction must equal the source episode's.
"""
import json
import os
from pathlib import Path

SRC = Path("/mnt/cpfs/shared/datasets/memmimic/v1/push_cube")
GEN = Path("/mnt/cpfs/workspace/memory-openwam/data/push_cube_xep/gen/ep2_known_friction/episode_data.zarr")
GEN_WRONG = Path("/mnt/cpfs/workspace/memory-openwam/data/push_cube_xep/gen/ep2_wrong_prior/episode_data.zarr")
OFFSET_WRONG = 2000
ROOT = Path("/mnt/cpfs/workspace/memory-openwam/data/push_cube_xep")
LAT_SRC = Path("/mnt/cpfs/workspace/memory-openwam/cache/push_cube_latents")
OFFSET = 1000


def link(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and os.readlink(dst) == str(src):
            return
        raise FileExistsError(dst)
    dst.symlink_to(src)


def main() -> None:
    import sys

    with_wrong = "--with-wrong-prior" in sys.argv
    view = ROOT / ("view_v2" if with_wrong else "view")
    z = view / "episode_data.zarr"
    z.mkdir(parents=True, exist_ok=True)
    (z / ".zgroup").write_text((SRC / "episode_data.zarr" / ".zgroup").read_text())
    for name in ("openwam_normalization_stats.npy", "openwam_normalization_stats_delta.npy"):
        link(SRC / name, view / name)
    lat = ROOT / "latents"
    lat.mkdir(exist_ok=True)
    prior, n_src, n_gen, n_fail = {}, 0, 0, 0
    for i in range(500):
        s = SRC / "episode_data.zarr" / f"episode_{i}"
        link(s, z / f"episode_{i}")
        link(LAT_SRC / f"episode_{i}.pt", lat / f"episode_{i}.pt")
        n_src += 1
        g = GEN / f"episode_{i}"
        if not (g / ".zattrs").is_file():
            continue
        ga, sa = json.loads((g / ".zattrs").read_text()), json.loads((s / ".zattrs").read_text())
        if "episode_config" not in ga or "is_successful" not in ga:
            continue  # still being written
        if not ga["is_successful"]:
            n_fail += 1
            continue  # the known-friction expert missed: not a demonstration of using the prior
        gc, sc = ga["episode_config"], sa["episode_config"]
        if not gc.get("known_friction") or abs(gc["sliding_friction"] - sc["sliding_friction"]) > 1e-12:
            raise ValueError(f"session {i}: generated episode is not a known-friction copy of the source")
        link(g, z / f"episode_{OFFSET + i}")
        prior[str(OFFSET + i)] = i
        n_gen += 1
        if not with_wrong:
            continue
        w = GEN_WRONG / f"episode_{i}"
        if not (w / ".zattrs").is_file():
            continue
        wa = json.loads((w / ".zattrs").read_text())
        if "episode_config" not in wa or "is_successful" not in wa:
            continue
        if not wa["is_successful"]:
            n_fail += 1
            continue
        wc = wa["episode_config"]
        if wc.get("prior_episode_idx") != i or wc.get("prior_gear") is None:
            raise ValueError(f"session {i}: wrong-prior episode does not point at source episode {i}")
        link(w, z / f"episode_{OFFSET_WRONG + i}")
        prior[str(OFFSET_WRONG + i)] = i
        n_gen += 1
    (view / "prior_map.json").write_text(json.dumps(prior, indent=0))
    print(f"view: {n_src} source + {n_gen} episode-2 episodes ({n_fail} unsuccessful skipped) -> {view}")


if __name__ == "__main__":
    main()
