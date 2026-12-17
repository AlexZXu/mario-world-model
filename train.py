import argparse
import time
import zlib

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

import storage
from world_model import CONTEXT, WorldModel, next_frame_loss

BATCH_SIZE = 64
LR = 3e-4
MAX_STEPS = 20_000
NUM_WORKERS = 4  # DataLoader processes downloading + decoding shards in parallel
PREFETCH = 4  # batches buffered per worker
LOG_EVERY = 100
CKPT_EVERY = 1_000
POLL_SECONDS = 10  # how long a worker sleeps when it has no shards yet


class ShardStream(IterableDataset):
    # Streams batches from whatever shards exist, forever. Each worker re-lists the
    # bucket after every pass, so shards uploaded while training is running get picked
    # up without restarting anything. That's the "continuous" part of the pipeline.
    #
    # Shards are assigned to workers by a hash of their name rather than by position in
    # the listing: two workers listing at slightly different times would otherwise
    # disagree on who owns which shard.
    def __init__(self, root: str, batch_size: int):
        self.root = root
        self.batch_size = batch_size

    def __iter__(self):
        info = get_worker_info()
        worker_id, num_workers = (0, 1) if (info is None) else (info.id, info.num_workers)
        # The filesystem is created inside the worker: s3fs clients hold an event loop
        # and connections that shouldn't be shared across processes.
        fs, root = storage.get_fs(self.root)
        rng = np.random.default_rng()

        while True:
            mine = [s for s in storage.list_shards(fs, root) if zlib.crc32(s.encode()) % num_workers == worker_id]
            if (len(mine) == 0):
                time.sleep(POLL_SECONDS)
                continue
            rng.shuffle(mine)
            for path in mine:
                yield from self._batches(storage.read_shard(fs, path), rng)

    def _batches(self, shard: dict, rng):
        frames, actions = shard["frames"], shard["actions"]
        # frames shape: (episodes, T + 1, H, W) uint8, actions shape: (episodes, T)
        E, T = actions.shape
        # every (episode, t) where t is the last context frame and t + 1 exists
        e = np.repeat(np.arange(E), T - CONTEXT + 1)
        t = np.tile(np.arange(CONTEXT - 1, T), E)
        offsets = np.arange(-CONTEXT + 1, 1)

        # A batch only mixes samples from one shard. A shard holds 80 independent
        # episodes, which is plenty of diversity for this test, and it means each worker
        # only ever holds one shard in memory.
        perm = rng.permutation(len(e))
        for i in range(0, len(perm) - self.batch_size + 1, self.batch_size):
            idx = perm[i:i + self.batch_size]
            ee, tt = e[idx], t[idx]
            X = frames[ee[:, None], tt[:, None] + offsets]  # (batch, CONTEXT, H, W)
            a = actions[ee, tt]  # (batch,)
            y = frames[ee, tt + 1][:, None]  # (batch, 1, H, W)
            # Kept as uint8 until it reaches the device: 4x less to copy than float32.
            yield torch.from_numpy(X), torch.from_numpy(a), torch.from_numpy(y)


def get_device() -> torch.device:
    if (torch.cuda.is_available()):
        return torch.device("cuda")
    if (torch.backends.mps.is_available()):
        return torch.device("mps")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="./data", help="local dir or s3://bucket/prefix")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--log-every", type=int, default=LOG_EVERY)
    parser.add_argument("--ckpt-every", type=int, default=CKPT_EVERY)
    args = parser.parse_args()

    device = get_device()
    fs, root = storage.get_fs(args.root)

    model = WorldModel().to(device)
    optimizer = optim.Adam(params=model.parameters(), lr=args.lr)
    step = 0

    ckpt = storage.load_latest_checkpoint(fs, root, device)
    if (ckpt is not None):
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        step = ckpt["step"]
        print(f"resumed from step {step}")

    loader = DataLoader(
        ShardStream(args.root, args.batch_size),
        batch_size=None,  # the dataset already yields batches
        num_workers=args.num_workers,
        prefetch_factor=PREFETCH if (args.num_workers > 0) else None,
        pin_memory=(device.type == "cuda"),
    )
    print(f"device={device}, workers={args.num_workers}, waiting for shards under {args.root}")

    data_time, n_samples, n_steps = 0.0, 0, 0
    loss_sum, mse_sum, copy_mse_sum = 0.0, 0.0, 0.0
    window_start = time.perf_counter()
    it = iter(loader)

    while step < args.max_steps:
        t0 = time.perf_counter()
        X, a, y = next(it)
        t1 = time.perf_counter()

        X = X.to(device, non_blocking=True).float() / 255
        a = a.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).float() / 255

        logits = model(X, a)
        loss = next_frame_loss(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # .item() syncs with the device, so the time between batches is real compute
        # rather than queued kernels, and data wait is measured honestly.
        loss_sum += loss.item()
        with torch.no_grad():
            mse_sum += torch.mean((torch.sigmoid(logits) - y) ** 2).item()
            # "the next frame equals the last frame" baseline: the model has only learned
            # dynamics once its MSE is clearly below this.
            copy_mse_sum += torch.mean((X[:, -1:] - y) ** 2).item()

        data_time += t1 - t0
        n_samples += X.shape[0]
        n_steps += 1
        step += 1

        if (step % args.log_every == 0):
            elapsed = time.perf_counter() - window_start
            n_shards = len(storage.list_shards(fs, root))
            print(f"step {step:>6} | loss {loss_sum / n_steps:.4f} "
                  f"| mse {mse_sum / n_steps:.5f} (copy baseline {copy_mse_sum / n_steps:.5f}) "
                  f"| {n_samples / elapsed:,.0f} samples/s | data wait {100 * data_time / elapsed:.0f}% "
                  f"| {n_shards} shards available", flush=True)
            data_time, n_samples, n_steps = 0.0, 0, 0
            loss_sum, mse_sum, copy_mse_sum = 0.0, 0.0, 0.0
            window_start = time.perf_counter()

        if (step % args.ckpt_every == 0 or step == args.max_steps):
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}
            storage.save_checkpoint(fs, root, step, state)
            print(f"saved checkpoint at step {step}")


if (__name__ == "__main__"):
    main()
