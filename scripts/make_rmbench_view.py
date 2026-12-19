"""Expose the RMBench demo tree in the RoboTwin layout the OpenWAM readers expect.

RMBench:  <rmbench>/data/<task>/demo_clean/{data/episode<N>.hdf5, instructions/, scene_info.json}
RoboTwin: <view>/<task>/<embodiment>_clean_50 -> <rmbench>/data/<task>/demo_clean   (symlink)

The view is a separate directory (the shared dataset stays read-only); the
multi-task reader also writes its eef normalization stats under
``<view>/meta/``.

    python scripts/make_rmbench_view.py \
        --rmbench_dir /mnt/cpfs/shared/datasets/rmbench/v1 \
        --view_dir /mnt/cpfs/workspace/memory-openwam/cache/rmbench_view
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rmbench_dir", required=True)
    parser.add_argument("--view_dir", required=True)
    parser.add_argument("--embodiment", default="aloha-agilex")
    parser.add_argument("--min_episodes", type=int, default=50, help="skip tasks that are not fully downloaded")
    args = parser.parse_args()

    src_root = Path(args.rmbench_dir) / "data"
    view = Path(args.view_dir)
    view.mkdir(parents=True, exist_ok=True)
    for task_dir in sorted(p for p in src_root.iterdir() if p.is_dir()):
        demo = task_dir / "demo_clean"
        n = len(list((demo / "data").glob("episode*.hdf5"))) if (demo / "data").is_dir() else 0
        if n < args.min_episodes:
            print(f"skip {task_dir.name}: {n} episodes")
            continue
        link = view / task_dir.name / f"{args.embodiment}_clean_50"
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            if os.readlink(link) != str(demo):
                raise RuntimeError(f"{link} points elsewhere: {os.readlink(link)}")
        else:
            link.symlink_to(demo)
        print(f"{task_dir.name}: {n} episodes -> {link}")


if __name__ == "__main__":
    main()
