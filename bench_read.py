import argparse
import time

import storage

# Reads shards as fast as possible with no model in the loop. If train.py reports a
# high data-wait %, run this on the same instance: it tells you whether the ceiling is
# S3/network throughput or the DataLoader/decoding side.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="./data", help="local dir or s3://bucket/prefix")
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=8, help="shards fetched at once")
    args = parser.parse_args()

    filesystem, root = storage.get_filesystem(args.root)
    shard_paths = storage.list_shards(filesystem, root)[:args.num_shards]
    print(f"reading {len(shard_paths)} shards from {args.root}")

    total_bytes = 0
    start_time = time.perf_counter()
    for group_start in range(0, len(shard_paths), args.concurrency):
        shard_group = shard_paths[group_start:group_start + args.concurrency]
        # cat with a list of paths: s3fs issues the GETs concurrently on its event loop.
        # Returns {path: file bytes}.
        contents_by_path = filesystem.cat(shard_group)
        total_bytes += sum(len(contents) for contents in contents_by_path.values())
    elapsed_seconds = time.perf_counter() - start_time

    total_mb = total_bytes / 1e6
    print(f"{total_mb:.0f} MB in {elapsed_seconds:.1f}s = {total_mb / elapsed_seconds:.1f} MB/s "
          f"({len(shard_paths) / elapsed_seconds:.2f} shards/s)")


if (__name__ == "__main__"):
    main()
