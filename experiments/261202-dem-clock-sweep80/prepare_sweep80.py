#!/usr/bin/env python3
"""Download and convert the full 80-task SWEEP-Bench dataset (`Damin3927/SWEEP-Bench`) to LeRobot v3.0.

Streams one 1,000-episode chunk at a time (`chunk-000` .. `chunk-015`, 16,000 episodes, 1,259,153 frames at
20 fps), encodes exterior + wrist cameras as AV1 video (~9 GB total on disk), writes the exact schema used by
`sweep20` and `serve_policy.py`, and deletes each raw parquet chunk immediately after conversion (unless
`--keep-raw` is passed) so peak disk usage stays ~20 GB instead of ~250 GB.

Default storage location: `/mnt/disk1/backup_user/25thanh.tk/sweep80`.

Usage:
    uv run python experiments/261202-dem-clock-sweep80/prepare_sweep80.py
    uv run python experiments/261202-dem-clock-sweep80/prepare_sweep80.py --max-episodes 5 --out /tmp/sweep80_smoke
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset

HF_REPO_ID = "Damin3927/SWEEP-Bench"
DEFAULT_OUT = Path("/mnt/disk1/backup_user/25thanh.tk/sweep80")
DEFAULT_WORK_DIR = Path("/tmp/sweep80_build")
DEFAULT_DL_DIR = Path("/mnt/disk1/backup_user/25thanh.tk/sweep80_dl")
DEFAULT_META_DIR = Path("/home/25thanh.tk/data/sweep_meta")

FEATURES: dict[str, dict[str, Any]] = {
    "observation.images.exterior": {
        "dtype": "video",
        "shape": (224, 224, 3),
        "names": ["height", "width", "channel"],
    },
    "observation.images.wrist": {
        "dtype": "video",
        "shape": (224, 224, 3),
        "names": ["height", "width", "channel"],
    },
    "observation.state": {
        "dtype": "float32",
        "shape": (8,),
        "names": ["j0", "j1", "j2", "j3", "j4", "j5", "j6", "gripper"],
    },
    "action": {
        "dtype": "float32",
        "shape": (8,),
        "names": ["j0", "j1", "j2", "j3", "j4", "j5", "j6", "gripper"],
    },
    "belt_speed": {
        "dtype": "float32",
        "shape": (1,),
        "names": ["v"],
    },
    "observation.environment_state": {
        "dtype": "float32",
        "shape": (1,),
        "names": ["speed"],
    },
}


def decode_image(cell: Any) -> np.ndarray:
    """Decode a Hugging Face parquet image cell (dict with `bytes`, raw bytes, or ndarray) to uint8 RGB."""
    if isinstance(cell, dict):
        raw = cell.get("bytes")
        if raw is not None:
            with Image.open(io.BytesIO(raw)) as img:
                return np.asarray(img.convert("RGB"), dtype=np.uint8)
        path = cell.get("path")
        if path:
            with Image.open(path) as img:
                return np.asarray(img.convert("RGB"), dtype=np.uint8)
    elif isinstance(cell, (bytes, bytearray)):
        with Image.open(io.BytesIO(cell)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(cell, dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    return arr


def ensure_meta(meta_dir: Path, dl_dir: Path) -> Path:
    """Return a directory containing `meta/bench_episode_provenance.jsonl` and `meta/tasks.jsonl`."""
    prov = meta_dir / "meta" / "bench_episode_provenance.jsonl"
    if prov.is_file():
        return meta_dir
    target = dl_dir / "meta_repo"
    print(f"Downloading SWEEP-Bench metadata from {HF_REPO_ID} -> {target}", flush=True)
    snapshot_download(
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        local_dir=str(target),
        allow_patterns=["meta/*", "README.md"],
    )
    return target


def load_metadata(meta_root: Path) -> tuple[dict[int, dict[str, Any]], dict[int, str]]:
    """Load per-episode provenance (`belt_speed`, `prompt`, `gym_id`) and `task_index -> task` table."""
    provenance: dict[int, dict[str, Any]] = {}
    with open(meta_root / "meta" / "bench_episode_provenance.jsonl") as f:
        for line in f:
            row = json.loads(line)
            provenance[int(row["episode_index"])] = row
    tasks: dict[int, str] = {}
    with open(meta_root / "meta" / "tasks.jsonl") as f:
        for line in f:
            row = json.loads(line)
            tasks[int(row["task_index"])] = str(row["task"])
    return provenance, tasks


def parse_chunks(spec: str) -> list[int]:
    """Parse a chunk spec such as `0-15` or `0,1,2` into sorted chunk indices."""
    chunks: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            chunks.extend(range(int(lo), int(hi) + 1))
        else:
            chunks.append(int(part))
    return sorted(set(chunks))


def convert_episode(
    dataset: LeRobotDataset,
    parquet_path: Path,
    provenance: dict[int, dict[str, Any]],
    tasks: dict[int, str],
) -> tuple[int, str, float]:
    """Read one SWEEP-Bench v2.1 episode parquet and append it to `dataset`."""
    table = pq.read_table(parquet_path)
    n_frames = table.num_rows
    ep_idx = int(table["episode_index"][0].as_py())
    prov = provenance.get(ep_idx, {})

    v_raw = float(prov.get("belt_speed", 0.0))
    v_enc = (abs(v_raw) - 0.25) / 0.15
    belt_speed = np.array([v_raw], dtype=np.float32)
    env_state = np.array([v_enc], dtype=np.float32)

    task_str = prov.get("prompt")
    if not task_str:
        t_idx = int(table["task_index"][0].as_py())
        task_str = tasks.get(t_idx, "")

    ext_col = table["exterior_image_1_left"].to_pylist()
    wrist_col = table["wrist_image_left"].to_pylist()
    joints_col = table["joint_position"].to_pylist()
    grip_col = table["gripper_position"].to_pylist()
    act_col = table["actions"].to_pylist()

    for i in range(n_frames):
        joints = np.asarray(joints_col[i], dtype=np.float32).reshape(-1)
        grip = np.asarray(grip_col[i], dtype=np.float32).reshape(-1)
        state = np.concatenate([joints, grip], axis=0)
        action = np.asarray(act_col[i], dtype=np.float32).reshape(-1)
        dataset.add_frame(
            {
                "observation.images.exterior": decode_image(ext_col[i]),
                "observation.images.wrist": decode_image(wrist_col[i]),
                "observation.state": state,
                "action": action,
                "belt_speed": belt_speed,
                "observation.environment_state": env_state,
                "task": task_str,
            }
        )
    dataset.save_episode()
    return n_frames, str(prov.get("gym_id", "unknown")), v_raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Final LeRobot v3.0 dataset directory.")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK_DIR,
        help="Local-disk staging dir for LeRobot video encoding (avoids NFS silly-rename rmtree errors).",
    )
    parser.add_argument(
        "--repo-id", type=str, default="local/sweep80", help="LeRobot repo_id recorded in metadata."
    )
    parser.add_argument(
        "--dl-dir", type=Path, default=DEFAULT_DL_DIR, help="Staging directory for downloaded chunks."
    )
    parser.add_argument(
        "--meta-dir", type=Path, default=DEFAULT_META_DIR, help="Existing SWEEP-Bench meta directory."
    )
    parser.add_argument(
        "--chunks", type=str, default="0-15", help="Chunk indices to convert (default: 0-15 = all 80 tasks)."
    )
    parser.add_argument(
        "--max-episodes", type=int, default=0, help="Optional cap on total episodes (for smoke tests)."
    )
    parser.add_argument("--download-workers", type=int, default=8, help="Concurrent HF download workers.")
    parser.add_argument("--encoder-threads", type=int, default=4, help="Threads per AV1 video encoder.")
    parser.add_argument("--image-writer-threads", type=int, default=4, help="Async image writer threads.")
    parser.add_argument(
        "--keep-raw", action="store_true", help="Keep raw downloaded parquet chunks after encoding."
    )
    parser.add_argument(
        "--keep-work", action="store_true", help="Keep local `--work-dir` after copying to `--out`."
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Remove existing `--out` and `--work-dir` before starting."
    )
    args = parser.parse_args()

    same_dir = args.work_dir.resolve() == args.out.resolve()
    if args.out.exists():
        if not args.overwrite:
            raise FileExistsError(f"{args.out} already exists. Pass --overwrite to rebuild it.")
        shutil.rmtree(args.out)
    if args.work_dir.exists() and not same_dir:
        shutil.rmtree(args.work_dir)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.work_dir.parent.mkdir(parents=True, exist_ok=True)
    args.dl_dir.mkdir(parents=True, exist_ok=True)

    meta_root = ensure_meta(args.meta_dir, args.dl_dir)
    provenance, tasks = load_metadata(meta_root)
    print(f"Loaded metadata: {len(provenance)} episodes, {len(tasks)} instructions", flush=True)
    print(f"Building on local disk: {args.work_dir} -> final destination: {args.out}", flush=True)

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=20,
        features=FEATURES,
        root=args.work_dir,
        robot_type="panda",
        use_videos=True,
        image_writer_threads=args.image_writer_threads,
        video_backend="pyav",
        streaming_encoding=True,
        encoder_threads=args.encoder_threads,
    )

    chunks = parse_chunks(args.chunks)
    total_eps = 0
    total_frames = 0
    t_start = time.perf_counter()

    try:
        for chunk_idx in chunks:
            if args.max_episodes and total_eps >= args.max_episodes:
                break
            chunk_name = f"chunk-{chunk_idx:03d}"
            chunk_dir = args.dl_dir / "data" / chunk_name
            if args.max_episodes and args.max_episodes < 1000:
                patterns = [
                    f"data/{chunk_name}/episode_{ep:06d}.parquet"
                    for ep in range(chunk_idx * 1000, chunk_idx * 1000 + args.max_episodes - total_eps)
                ]
            else:
                patterns = [f"data/{chunk_name}/*.parquet"]

            print(f"[{chunk_name}] downloading {len(patterns)} pattern(s) -> {args.dl_dir}", flush=True)
            snapshot_download(
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                local_dir=str(args.dl_dir),
                allow_patterns=patterns,
                max_workers=args.download_workers,
            )

            parquets = sorted(chunk_dir.glob("episode_*.parquet"))
            print(f"[{chunk_name}] converting {len(parquets)} episodes...", flush=True)
            for p in parquets:
                if args.max_episodes and total_eps >= args.max_episodes:
                    break
                n_frames, gym_id, v_raw = convert_episode(dataset, p, provenance, tasks)
                total_eps += 1
                total_frames += n_frames
                if total_eps % 50 == 0 or total_eps <= 5:
                    elapsed = time.perf_counter() - t_start
                    rate = total_eps / max(elapsed, 1e-6)
                    print(
                        f"  ep={total_eps:5d} frames={total_frames:7d} ({rate:5.1f} ep/s) "
                        f"last={gym_id} n={n_frames} v={v_raw:.3f}",
                        flush=True,
                    )

            if not args.keep_raw and chunk_dir.exists():
                shutil.rmtree(chunk_dir)
                print(f"[{chunk_name}] cleaned raw parquets", flush=True)
    finally:
        dataset.finalize()

    if not same_dir:
        print(f"Copying finalized dataset {args.work_dir} -> {args.out} ...", flush=True)
        shutil.copytree(args.work_dir, args.out)
        if not args.keep_work:
            shutil.rmtree(args.work_dir)
            print(f"Cleaned local work dir {args.work_dir}", flush=True)

    elapsed = time.perf_counter() - t_start
    print(
        f"Done: {total_eps} episodes, {total_frames} frames written to {args.out} in {elapsed / 60:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
