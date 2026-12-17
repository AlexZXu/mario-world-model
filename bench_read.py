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

    fs, root = storage.get_fs(args.root)
    shards = storage.list_shards(fs, root)[:args.num_shards]
    print(f"reading {len(shards)} shards from {args.root}")

    total_bytes = 0
    t0 = time.perf_counter()
    for i in range(0, len(shards), args.concurrency):
        batch = shards[i:i + args.concurrency]
        # cat with a list of paths: s3fs issues the GETs concurrently on its event loop
        data = fs.cat(batch)
        total_bytes += sum(len(v) for v in data.values())
    elapsed = time.perf_counter() - t0

    print(f"{total_bytes / 1e6:.0f} MB in {elapsed:.1f}s = {total_bytes / 1e6 / elapsed:.1f} MB/s "
          f"({len(shards) / elapsed:.2f} shards/s)")


if (__name__ == "__main__"):
    main()
