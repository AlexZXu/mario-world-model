import io
import json

import fsspec
import numpy as np
import torch

# Layout under the root (a local dir or s3://bucket/prefix):
#   shards/<name>.npz        the data
#   manifests/<name>.json    written only after the shard upload finishes
#   checkpoints/step_<n>.pt  plus checkpoints/latest.json pointing at the newest one
#
# The trainer only reads shards that have a manifest. That's the commit protocol:
# a shard still being written (or a worker that died mid-upload) is never read.


def get_fs(root: str):
    fs, path = fsspec.core.url_to_fs(root)
    return fs, path.rstrip("/")


def _is_local(fs) -> bool:
    return "file" in fs.protocol


def _pipe(fs, path: str, data: bytes):
    # Local writes need the parent dir to exist. S3 has no real dirs, and calling
    # makedirs on an s3 path can try to create a bucket, so only do it locally.
    if (_is_local(fs)):
        fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)
    fs.pipe_file(path, data)


def write_shard(fs, root: str, name: str, arrays: dict, meta: dict) -> int:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    data = buf.getvalue()
    _pipe(fs, f"{root}/shards/{name}.npz", data)
    _pipe(fs, f"{root}/manifests/{name}.json", json.dumps({**meta, "bytes": len(data)}).encode())
    return len(data)


def list_shards(fs, root: str) -> list[str]:
    # s3fs caches listings, so without this a long-running trainer would never see
    # shards uploaded after its first listing.
    fs.invalidate_cache(f"{root}/manifests")
    manifests = fs.glob(f"{root}/manifests/*.json")
    names = [m.rsplit("/", 1)[1][:-len(".json")] for m in manifests]
    return sorted(f"{root}/shards/{n}.npz" for n in names)


def read_shard(fs, path: str) -> dict:
    with np.load(io.BytesIO(fs.cat_file(path))) as f:
        return {k: f[k] for k in f.files}


def save_checkpoint(fs, root: str, step: int, state: dict):
    buf = io.BytesIO()
    torch.save(state, buf)
    path = f"{root}/checkpoints/step_{step:08d}.pt"
    _pipe(fs, path, buf.getvalue())
    # Pointer written last, same idea as the manifests: it never names a partial file.
    _pipe(fs, f"{root}/checkpoints/latest.json", json.dumps({"step": step, "path": path}).encode())


def load_latest_checkpoint(fs, root: str, device) -> dict | None:
    pointer = f"{root}/checkpoints/latest.json"
    fs.invalidate_cache(f"{root}/checkpoints")
    if (not fs.exists(pointer)):
        return None
    path = json.loads(fs.cat_file(pointer))["path"]
    return torch.load(io.BytesIO(fs.cat_file(path)), map_location=device)
