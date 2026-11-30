"""Immutable trajectory shards, verified object storage, and bounded local reads."""
from bisect import bisect_right
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import io
import json
import math
from pathlib import Path
import random
import shutil
from urllib.parse import urlparse
import zipfile

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler

SCHEMA = 'mario-shards-v1'


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(content):
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def episode_split(identity):
    # Content identity keeps identical visual trajectories in the same split.
    bucket = int(hashlib.sha256(identity.encode()).hexdigest()[:16], 16) % 100
    return 'test' if bucket < 15 else 'val' if bucket < 30 else 'train'


def s3_location(uri):
    parsed = urlparse(uri)
    if parsed.scheme != 's3' or not parsed.netloc or not parsed.path.strip('/'):
        raise ValueError('Expected s3://bucket/key')
    return parsed.netloc, parsed.path.lstrip('/')


def fetch(uri, destination):
    if uri.startswith('s3://'):
        import boto3
        boto3.client('s3').download_file(*s3_location(uri), str(destination))
    else:
        shutil.copyfile(uri, destination)


def publish(path, uri):
    """Verify bytes read back from storage before caller may remove local data."""
    if uri.startswith('s3://'):
        import boto3
        client = boto3.client('s3')
        bucket, key = s3_location(uri)
        client.upload_file(str(path), bucket, key)
        response = client.get_object(Bucket=bucket, Key=key)
        h = hashlib.sha256()
        with response['Body'] as body:
            for block in iter(lambda: body.read(1024 * 1024), b''):
                h.update(block)
        actual = h.hexdigest()
    else:
        destination = Path(uri)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        actual = digest(destination)
    if actual != digest(path):
        raise ValueError(f'Upload verification failed: {uri}')


def build_shard(root, output, stride=4):
    """Store all original files; index only sampled vision frames."""
    if stride < 1:
        raise ValueError('stride must be positive')
    root, output = Path(root), Path(output)
    records = {s: [] for s in ('train', 'val', 'test')}
    seen = set()
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_STORED) as archive:
        for steps in sorted(root.rglob('steps.jsonl')):
            rows = [json.loads(line) for line in steps.read_text().splitlines() if line.strip()]
            if not rows:
                raise ValueError(f'Empty episode: {steps}')
            h = hashlib.sha256()
            for i, row in enumerate(rows):
                path = (steps.parent / row['rgb']).resolve()
                if row['frame'] != i or not path.is_relative_to(steps.parent.resolve()):
                    raise ValueError(f'Invalid frame/path: {steps}')
                checksum = digest(path)
                if checksum != row['rgb_sha256']:
                    raise ValueError(f'Image checksum mismatch: {path}')
                with Image.open(path) as image:
                    if image.size != (256, 240) or image.mode not in ('RGB', 'RGBA'):
                        raise ValueError(f'Invalid image: {path}')
                h.update(checksum.encode())
            identity = h.hexdigest()
            split = episode_split(identity)
            if identity not in seen:
                from .data import evaluation_state
                for row in rows[::stride]:
                    records[split].append(dict(path=str((steps.parent / row['rgb']).relative_to(root)),
                        frame=row['frame'], level=row['state']['level'], episode=identity,
                        state=evaluation_state(row['state']), action=row['action']))
            seen.add(identity)
        for path in sorted(root.rglob('*')):
            if path.is_file():
                archive.write(path, str(path.relative_to(root)))
        for split, items in records.items():
            archive.writestr(f'_index/{split}.json', json.dumps(items))
    return dict(sha256=digest(output), bytes=output.stat().st_size,
                counts={s: len(r) for s, r in records.items()})


class ShardCache:
    def __init__(self, root, limit):
        if limit < 2:
            raise ValueError('Shard cache requires at least two slots')
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.limit = limit

    @contextmanager
    def open(self, entry):
        # Shared across workers/ranks: eviction cannot race with a reader.
        with (self.root / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.root / (entry['sha256'] + '.zip')
            if not path.exists():
                for stale in self.root.glob('*.partial'):
                    stale.unlink()
                files = sorted(self.root.glob('*.zip'), key=lambda p: p.stat().st_mtime_ns)
                while len(files) >= self.limit:
                    files.pop(0).unlink()
                temporary = path.with_suffix('.partial')
                try:
                    fetch(entry['uri'], temporary)
                    if temporary.stat().st_size != entry['bytes'] or digest(temporary) != entry['sha256']:
                        raise ValueError(f'Shard checksum mismatch: {entry["uri"]}')
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
            path.touch()
            with zipfile.ZipFile(path) as archive:
                yield archive


class ShardRecords:
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        shard, local = self.dataset.locate(index)
        return self.dataset.metadata(shard)[local]


class ShardDataset(Dataset):
    def __init__(self, manifest, split, cache, cache_shards=3):
        self.manifest = json.loads(Path(manifest).read_text())
        content = dict(self.manifest)
        expected = content.pop('fingerprint')
        if content.get('schema') != SCHEMA or fingerprint(content) != expected:
            raise ValueError('Shard snapshot fingerprint mismatch')
        if not cache:
            raise ValueError('Shard datasets require --cache (local download directory)')
        self.split = split
        self.entries = [e for e in content['shards'] if e['counts'][split]]
        self.ends = []
        for e in self.entries:
            self.ends.append((self.ends[-1] if self.ends else 0) + e['counts'][split])
        if not self.ends:
            raise ValueError(f'Empty {split} split: collect more episodes')
        self.cache = ShardCache(cache, cache_shards)
        self.records = ShardRecords(self)
        self._metadata = OrderedDict()
        self._executor = self._future = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state['_executor'] = state['_future'] = None
        return state

    def __len__(self):
        return self.ends[-1]

    def locate(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        shard = bisect_right(self.ends, index)
        return shard, index - (self.ends[shard-1] if shard else 0)

    def metadata(self, shard):
        if shard not in self._metadata:
            with self.cache.open(self.entries[shard]) as archive:
                items = json.loads(archive.read(f'_index/{self.split}.json'))
            if len(items) != self.entries[shard]['counts'][self.split]:
                raise ValueError('Shard index count mismatch')
            self._metadata[shard] = items
            while len(self._metadata) > 2:
                self._metadata.popitem(last=False)
        self._metadata.move_to_end(shard)
        return self._metadata[shard]

    def prefetch(self, shard):
        if self._future is not None and not self._future.done():
            return
        if self._future is not None:
            self._future.result()
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1)
        def download():
            with self.cache.open(self.entries[shard]):
                pass
        self._future = self._executor.submit(download)

    def __getitem__(self, index):
        shard, local = self.locate(index)
        record = self.metadata(shard)[local]
        with self.cache.open(self.entries[shard]) as archive:
            raw = archive.read(record['path'])
        with Image.open(io.BytesIO(raw)) as image:
            rgb = np.array(image.convert('RGB'), dtype=np.float32) / 255
        return torch.from_numpy(rgb).permute(2, 0, 1), index


class ShardSampler(Sampler):
    """Shuffle shards and frames locally; memory bounded by shard count/size."""
    def __init__(self, dataset, seed, epoch, rank=0, world_size=1, balanced=True):
        self.dataset, self.seed, self.epoch = dataset, seed, epoch
        self.rank, self.world_size, self.balanced = rank, world_size, balanced
        self.read_start = 0
        self.groups = defaultdict(list)
        for i, entry in enumerate(dataset.entries):
            self.groups[entry['level']].append(i)
        self.counts = {level: sum(dataset.entries[i]['counts'][dataset.split] for i in ids)
                       for level, ids in self.groups.items()}
        self.total = max(self.counts.values()) * len(self.counts) if balanced else len(dataset)

    def __len__(self):
        return math.ceil(self.total / self.world_size)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        # Build only one cycle at a time, even for heavily imbalanced levels.
        remaining = {level: max(self.counts.values()) if self.balanced else count
                     for level, count in self.counts.items()}
        def visits():
            while any(remaining.values()):
                cycle = [shard for level, shards in sorted(self.groups.items())
                         if remaining[level] for shard in shards]
                rng.shuffle(cycle)
                for shard in cycle:
                    level = self.dataset.entries[shard]['level']
                    count = min(remaining[level], self.dataset.entries[shard]['counts'][self.dataset.split])
                    if count:
                        remaining[level] -= count
                        yield shard, count
        iterator = iter(visits())
        current = next(iterator, None)
        position = 0
        first = None
        while current is not None:
            shard, count = current
            upcoming = next(iterator, None)
            # Skipped resume batches reconstruct RNG order without fetching old shards.
            if position + count > self.read_start:
                self.dataset.metadata(shard)
                if upcoming is not None:
                    self.dataset.prefetch(upcoming[0])
            start = self.dataset.ends[shard-1] if shard else 0
            ids = list(range(self.dataset.entries[shard]['counts'][self.dataset.split]))
            rng.shuffle(ids)
            for local in ids[:count]:
                index = start + local
                if first is None:
                    first = index
                if position % self.world_size == self.rank:
                    yield index
                position += 1
            current = upcoming
        while position < len(self) * self.world_size:
            if position % self.world_size == self.rank:
                yield first
            position += 1
