import argparse
import multiprocessing
import os
import socket
import time
import uuid

import numpy as np

import storage
from env import BallEnv, StickyRandomPolicy, rollout

EPISODES_PER_SHARD = 80  # 80 episodes * 201 frames * 4 KB per frame ~= 66 MB per shard, uncompressed


def run_worker(root: str, worker_name: str, episodes_per_shard: int, num_shards: int, seed: int):
    filesystem, root = storage.get_filesystem(root)
    env = BallEnv(seed=seed)
    policy = StickyRandomPolicy(seed=seed + 1)

    run_forever = num_shards == 0
    shard_index = 0
    while (run_forever or shard_index < num_shards):
        rollout_start = time.perf_counter()
        episode_frames = []
        episode_actions = []
        for _ in range(episodes_per_shard):
            frames, actions = rollout(env, policy)
            episode_frames.append(frames)
            episode_actions.append(actions)
        # frames shape: (episodes, EPISODE_LENGTH + 1, FRAME_SIZE, FRAME_SIZE)
        # actions shape: (episodes, EPISODE_LENGTH)
        arrays = {"frames": np.stack(episode_frames), "actions": np.stack(episode_actions)}
        rollout_seconds = time.perf_counter() - rollout_start

        upload_start = time.perf_counter()
        shard_name = f"{worker_name}-{shard_index:06d}"
        metadata = {"worker": worker_name, "episodes": episodes_per_shard, "created": time.time()}
        shard_size_bytes = storage.write_shard(filesystem, root, shard_name, arrays, metadata)
        upload_seconds = time.perf_counter() - upload_start

        shard_size_mb = shard_size_bytes / 1e6
        print(f"[{worker_name}] shard {shard_index}: {shard_size_mb:.1f} MB, "
              f"rollout {rollout_seconds:.1f}s, upload {upload_seconds:.1f}s "
              f"({shard_size_mb / upload_seconds:.1f} MB/s)", flush=True)
        shard_index += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="./data", help="local dir or s3://bucket/prefix")
    parser.add_argument("--num-processes", type=int, default=1)
    parser.add_argument("--num-shards", type=int, default=0, help="per process, 0 = run forever")
    parser.add_argument("--episodes-per-shard", type=int, default=EPISODES_PER_SHARD)
    args = parser.parse_args()

    # Shard names must be unique across every machine writing to the bucket, so the
    # worker name carries the host plus a random suffix rather than just the process index.
    hostname = socket.gethostname().split(".")[0]
    run_id = f"{hostname}-{uuid.uuid4().hex[:6]}"
    base_seed = int.from_bytes(os.urandom(4), "little")

    processes = []
    for process_index in range(args.num_processes):
        worker_name = f"{run_id}-p{process_index}"
        worker_seed = base_seed + 1000 * process_index  # different seed per process, or they'd all collect the same episodes
        process = multiprocessing.Process(
            target=run_worker,
            args=(args.root, worker_name, args.episodes_per_shard, args.num_shards, worker_seed),
        )
        process.start()
        processes.append(process)

    for process in processes:
        process.join()


if (__name__ == "__main__"):
    main()
