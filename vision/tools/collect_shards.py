"""Collect bounded trajectory shards and publish immutable dataset snapshots."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vision.shards import SCHEMA, build_shard, fingerprint, publish


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True, help='Local scratch and restart journal')
    p.add_argument('--destination', required=True, help='Unique s3://bucket/prefix or local directory')
    p.add_argument('--levels', nargs='+', default=[f'{w}-{s}' for w in range(1, 9) for s in range(1, 5)])
    p.add_argument('--episodes', type=int, default=100, help='Episodes per level')
    p.add_argument('--episodes-per-shard', type=int, default=8)
    p.add_argument('--frames', type=int, default=1800)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=22000)
    p.add_argument('--stride', type=int, default=4)
    a = p.parse_args()
    if min(a.episodes, a.episodes_per_shard, a.frames, a.workers, a.stride) < 1:
        p.error('Counts and stride must be positive')
    all_levels = [f'{w}-{s}' for w in range(1, 9) for s in range(1, 5)]
    if len(set(a.levels)) != len(a.levels) or any(l not in all_levels for l in a.levels):
        p.error('Levels must be unique authored stages (1-1 through 8-4)')
    if not 0 <= a.seed < 1_000_000 or a.episodes >= 10_000_000:
        p.error('Use seed in [0, 1000000) and fewer than 10000000 episodes per level')
    if not a.destination.startswith('s3://'):
        a.destination = str(Path(a.destination).resolve())
        if Path(a.destination).is_relative_to(a.work.resolve()):
            p.error('Destination must be outside the scratch directory')
    a.work.mkdir(parents=True, exist_ok=True)
    lock = (a.work / '.collection.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        p.error('Another collector is using this work directory')
    try:
        settings = {k: v for k, v in vars(a).items() if k not in ('work', 'workers')}
        journal = a.work / 'progress.json'
        if journal.exists():
            progress = json.loads(journal.read_text())
            if progress['settings'] != settings:
                p.error('Resume requires identical collection settings and destination')
        else:
            progress = {'settings': settings, 'shards': []}
        collector = Path(__file__).resolve().parents[2] / 'mario-recreation/tools/collect.py'
        jobs = [(level, start) for start in range(0, a.episodes, a.episodes_per_shard) for level in a.levels]
        for job, (level, start) in enumerate(jobs):
            if job < len(progress['shards']):
                continue
            pending = a.work / 'pending'
            # Only this tool's unfinished scratch is regenerated on restart.
            if pending.exists():
                shutil.rmtree(pending)
            pending.mkdir()
            recordings = pending / 'recordings'
            recordings.mkdir()
            def collect(ep):
                seed = a.seed + all_levels.index(level) * 10_000_000 + ep
                command = [sys.executable, str(collector), '--output', str(recordings / f'episode-{ep:08}'),
                           '--level', level, '--episodes', '1', '--frames', str(a.frames),
                           '--policy', 'random', '--seed', str(seed)]
                with (pending / f'{ep}.log').open('w') as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                list(pool.map(collect, range(start, min(a.episodes, start + a.episodes_per_shard))))
            archive = pending / 'shard.zip'
            entry = build_shard(recordings, archive, a.stride)
            entry.update(level=level, uri=f'{a.destination.rstrip("/")}/shards/{entry["sha256"]}.zip')
            publish(archive, entry['uri'])
            shards = progress['shards'] + [entry]
            snapshot = {'schema': SCHEMA, 'stride': a.stride, 'split_policy': 'visual-sha256-hash-70-15-15-v1',
                        'shards': shards}
            snapshot['fingerprint'] = fingerprint(snapshot)
            name = f'snapshot-{job+1:06}-{snapshot["fingerprint"][:12]}.json'
            path = pending / name
            path.write_text(json.dumps(snapshot, indent=2) + '\n')
            publish(path, f'{a.destination.rstrip("/")}/{name}')
            progress['shards'] = shards
            progress['snapshot'] = f'{a.destination.rstrip("/")}/{name}'
            temporary = journal.with_suffix('.tmp')
            temporary.write_text(json.dumps(progress, indent=2) + '\n')
            temporary.replace(journal)
            shutil.rmtree(pending)
            print(f'Published {progress["snapshot"]}', flush=True)
        print(f'Complete: {progress["snapshot"]}', flush=True)
    finally:
        lock.close()


if __name__ == '__main__':
    main()
