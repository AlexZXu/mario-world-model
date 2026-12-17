import argparse
import multiprocessing as mp
import os
import socket
import time
import uuid

import numpy as np

import storage
from env import BallEnv, StickyRandomPolicy, rollout

EPISODES_PER_SHARD = 80  # 80 * 201 frames * 4 KB ~= 66 MB per shard, uncompressed


def run_worker(root: str, worker_id: str, episodes_per_shard: int, num_shards: int, seed: int):
    fs, root = storage.get_fs(root)
    env = BallEnv(seed=seed)
    policy = StickyRandomPolicy(seed=seed + 1)

    shard_idx = 0
    while (num_shards == 0 or shard_idx < num_shards):
        t0 = time.perf_counter()
        episodes = [rollout(env, policy) for _ in range(episodes_per_shard)]
        # frames shape: (episodes, EPISODE_LEN + 1, SIZE, SIZE), actions shape: (episodes, EPISODE_LEN)
        frames = np.stack([e[0] for e in episodes])
        actions = np.stack([e[1] for e in episodes])
        t1 = time.perf_counter()

        name = f"{worker_id}-{shard_idx:06d}"
        meta = {"worker": worker_id, "episodes": len(episodes), "created": time.time()}
        n_bytes = storage.write_shard(fs, root, name, {"frames": frames, "actions": actions}, meta)
        t2 = time.perf_counter()

        print(f"[{worker_id}] shard {shard_idx}: {n_bytes / 1e6:.1f} MB, "
              f"rollout {t1 - t0:.1f}s, upload {t2 - t1:.1f}s ({n_bytes / 1e6 / (t2 - t1):.1f} MB/s)",
              flush=True)
        shard_idx += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="./data", help="local dir or s3://bucket/prefix")
    parser.add_argument("--num-procs", type=int, default=1)
    parser.add_argument("--num-shards", type=int, default=0, help="per process, 0 = run forever")
    parser.add_argument("--episodes-per-shard", type=int, default=EPISODES_PER_SHARD)
    args = parser.parse_args()

    # Shard names must be unique across every machine writing to the bucket, so the
    # worker id carries the host plus a random suffix rather than just the process index.
    run_id = f"{socket.gethostname().split('.')[0]}-{uuid.uuid4().hex[:6]}"
    base_seed = int.from_bytes(os.urandom(4), "little")

    procs = []
    for i in range(args.num_procs):
        p = mp.Process(target=run_worker,
                       args=(args.root, f"{run_id}-p{i}", args.episodes_per_shard, args.num_shards, base_seed + 1000 * i))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()


if (__name__ == "__main__"):
    main()
