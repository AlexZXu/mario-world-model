import argparse
import time
import zlib

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

import storage
from world_model import CONTEXT_FRAMES, WorldModel, next_frame_loss

BATCH_SIZE = 64
LEARNING_RATE = 3e-4
MAX_STEPS = 20_000
NUM_LOADER_WORKERS = 4  # DataLoader processes downloading + decoding shards in parallel
BATCHES_PREFETCHED_PER_WORKER = 4
LOG_EVERY = 100
CHECKPOINT_EVERY = 1_000
SECONDS_BETWEEN_POLLS = 10  # how long a worker sleeps when it has no shards yet


class ShardStream(IterableDataset):
    # Streams batches from whatever shards exist, forever. Each worker re-lists the
    # bucket after every pass, so shards uploaded while training is running get picked
    # up without restarting anything. That's the "continuous" part of the pipeline.
    #
    # One copy of this object runs inside each DataLoader worker process.
    def __init__(self, root: str, batch_size: int):
        self.root = root
        self.batch_size = batch_size

    def __iter__(self):
        worker_info = get_worker_info()
        if (worker_info is None):  # num_workers=0: everything runs in the main process
            worker_id, num_workers = 0, 1
        else:
            worker_id, num_workers = worker_info.id, worker_info.num_workers

        # The filesystem is created inside the worker: s3fs clients hold an event loop
        # and connections that shouldn't be shared across processes.
        filesystem, root = storage.get_filesystem(self.root)
        random_generator = np.random.default_rng()

        while True:
            all_shards = storage.list_shards(filesystem, root)
            my_shards = [path for path in all_shards if self._owner_of(path, num_workers) == worker_id]

            if (len(my_shards) == 0):
                time.sleep(SECONDS_BETWEEN_POLLS)
                continue

            random_generator.shuffle(my_shards)
            for shard_path in my_shards:
                shard = storage.read_shard(filesystem, shard_path)
                yield from self._batches_from_shard(shard, random_generator)

    @staticmethod
    def _owner_of(shard_path: str, num_workers: int) -> int:
        # Shards are assigned to workers by a hash of their name rather than by position
        # in the listing: two workers listing at slightly different times would otherwise
        # disagree on who owns which shard. crc32 instead of hash() because Python's
        # hash() of a string is randomized per process.
        return zlib.crc32(shard_path.encode()) % num_workers

    def _batches_from_shard(self, shard: dict, random_generator):
        frames = shard["frames"]  # (num_episodes, episode_length + 1, 64, 64) uint8
        actions = shard["actions"]  # (num_episodes, episode_length)
        num_episodes, episode_length = actions.shape

        # A sample is identified by (episode, t), where t is the current frame:
        #   input  X = frames t - CONTEXT_FRAMES + 1 .. t of that episode
        #   action   = actions[t]
        #   target y = frame t + 1
        # So t runs from CONTEXT_FRAMES - 1 (enough history) to episode_length - 1 (a next
        # frame exists). Build one flat list of (episode, t) pairs covering every sample.
        timesteps_per_episode = np.arange(CONTEXT_FRAMES - 1, episode_length)
        sample_episodes = np.repeat(np.arange(num_episodes), len(timesteps_per_episode))
        sample_timesteps = np.tile(timesteps_per_episode, num_episodes)
        num_samples = len(sample_episodes)

        # e.g. with 2 context frames: [-1, 0], meaning frames t-1 and t
        context_offsets = np.arange(-CONTEXT_FRAMES + 1, 1)

        # A batch only mixes samples from one shard. A shard holds 80 independent
        # episodes, which is plenty of diversity for this test, and it means each worker
        # only ever holds one shard in memory.
        shuffled_samples = random_generator.permutation(num_samples)
        num_full_batches = num_samples // self.batch_size

        for batch_index in range(num_full_batches):
            batch_start = batch_index * self.batch_size
            batch_samples = shuffled_samples[batch_start:batch_start + self.batch_size]
            batch_episodes = sample_episodes[batch_samples]  # (batch,)
            batch_timesteps = sample_timesteps[batch_samples]  # (batch,)

            # Broadcasting (batch, 1) against (CONTEXT_FRAMES,) gives a (batch, CONTEXT_FRAMES)
            # grid of frame indices, so this picks every context frame of every sample at once.
            context_frame_indices = batch_timesteps[:, None] + context_offsets
            X = frames[batch_episodes[:, None], context_frame_indices]  # (batch, CONTEXT_FRAMES, 64, 64)
            batch_actions = actions[batch_episodes, batch_timesteps]  # (batch,)
            y = frames[batch_episodes, batch_timesteps + 1]  # (batch, 64, 64)
            y = y[:, None]  # (batch, 1, 64, 64), channel dim to match the model's output

            # Kept as uint8 until it reaches the device: 4x less to copy than float32.
            yield torch.from_numpy(X), torch.from_numpy(batch_actions), torch.from_numpy(y)


class TrainingStats:
    # Accumulates numbers between log lines, then averages them.
    def __init__(self):
        self.reset()

    def reset(self):
        self.window_start = time.perf_counter()
        self.seconds_waiting_for_data = 0.0
        self.num_samples = 0
        self.num_steps = 0

        self.loss_total = 0.0
        self.model_mse_total = 0.0
        self.copy_baseline_mse_total = 0.0

    def summary(self) -> str:
        elapsed_seconds = time.perf_counter() - self.window_start
        average_loss = self.loss_total / self.num_steps
        average_model_mse = self.model_mse_total / self.num_steps
        average_copy_baseline_mse = self.copy_baseline_mse_total / self.num_steps
        samples_per_second = self.num_samples / elapsed_seconds
        data_wait_percent = 100 * self.seconds_waiting_for_data / elapsed_seconds

        return (f"loss {average_loss:.4f} "
                f"| mse {average_model_mse:.5f} (copy baseline {average_copy_baseline_mse:.5f}) "
                f"| {samples_per_second:,.0f} samples/s "
                f"| data wait {data_wait_percent:.0f}%")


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
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--num-workers", type=int, default=NUM_LOADER_WORKERS)
    parser.add_argument("--log-every", type=int, default=LOG_EVERY)
    parser.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY)
    args = parser.parse_args()

    device = get_device()
    filesystem, root = storage.get_filesystem(args.root)

    model = WorldModel().to(device)
    optimizer = optim.Adam(params=model.parameters(), lr=args.learning_rate)
    step = 0

    checkpoint = storage.load_latest_checkpoint(filesystem, root, device)
    if (checkpoint is not None):
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step = checkpoint["step"]
        print(f"resumed from step {step}")

    using_workers = args.num_workers > 0
    loader = DataLoader(
        ShardStream(args.root, args.batch_size),
        batch_size=None,  # the dataset already yields whole batches
        num_workers=args.num_workers,
        prefetch_factor=BATCHES_PREFETCHED_PER_WORKER if (using_workers) else None,
        pin_memory=(device.type == "cuda"),
    )
    print(f"device={device}, workers={args.num_workers}, waiting for shards under {args.root}")

    batches = iter(loader)
    stats = TrainingStats()

    while step < args.max_steps:
        # Blocks until a DataLoader worker has a batch ready; this wait is the number the
        # pipeline test cares about.
        wait_start = time.perf_counter()
        X, actions, y = next(batches)
        stats.seconds_waiting_for_data += time.perf_counter() - wait_start

        X = X.to(device, non_blocking=True).float() / 255
        actions = actions.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).float() / 255

        next_frame_logits = model(X, actions)
        loss = next_frame_loss(next_frame_logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # .item() syncs with the device, so the time between batches is real compute
        # rather than queued kernels, and data wait is measured honestly.
        stats.loss_total += loss.item()
        with torch.no_grad():
            predicted_frame = torch.sigmoid(next_frame_logits)
            stats.model_mse_total += torch.mean((predicted_frame - y) ** 2).item()

            # "the next frame equals the last frame" baseline: the model has only learned
            # dynamics once its MSE is clearly below this.
            last_input_frame = X[:, -1:]
            stats.copy_baseline_mse_total += torch.mean((last_input_frame - y) ** 2).item()

        stats.num_samples += X.shape[0]
        stats.num_steps += 1
        step += 1

        if (step % args.log_every == 0):
            num_shards = len(storage.list_shards(filesystem, root))
            print(f"step {step:>6} | {stats.summary()} | {num_shards} shards available", flush=True)
            stats.reset()

        is_last_step = step == args.max_steps
        if (step % args.checkpoint_every == 0 or is_last_step):
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}
            storage.save_checkpoint(filesystem, root, step, state)
            print(f"saved checkpoint at step {step}")


if (__name__ == "__main__"):
    main()
