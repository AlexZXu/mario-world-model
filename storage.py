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
#
# `filesystem` everywhere below is an fsspec filesystem: LocalFileSystem for a local
# dir, S3FileSystem for s3://. Both have the same methods, so nothing else in the
# code needs to know which one it's talking to.


def get_filesystem(root: str):
    # Returns the filesystem plus the root path in the form that filesystem expects
    # (for S3 that's "bucket/prefix", without the "s3://").
    filesystem, root_path = fsspec.core.url_to_fs(root)
    return filesystem, root_path.rstrip("/")


def _is_local(filesystem) -> bool:
    return "file" in filesystem.protocol


def _write_file(filesystem, path: str, contents: bytes):
    # Local writes need the parent dir to exist. S3 has no real dirs, and calling
    # makedirs on an s3 path can try to create a bucket, so only do it locally.
    if (_is_local(filesystem)):
        parent_dir = path.rsplit("/", 1)[0]
        filesystem.makedirs(parent_dir, exist_ok=True)
    filesystem.pipe_file(path, contents)


def _shard_path(root: str, shard_name: str) -> str:
    return f"{root}/shards/{shard_name}.npz"


def _manifest_path(root: str, shard_name: str) -> str:
    return f"{root}/manifests/{shard_name}.json"


def write_shard(filesystem, root: str, shard_name: str, arrays: dict, metadata: dict) -> int:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    shard_bytes = buffer.getvalue()

    # Order matters: the manifest is the "this shard is complete" signal, so it has to
    # be written after the shard itself.
    _write_file(filesystem, _shard_path(root, shard_name), shard_bytes)

    manifest = {**metadata, "bytes": len(shard_bytes)}
    _write_file(filesystem, _manifest_path(root, shard_name), json.dumps(manifest).encode())

    return len(shard_bytes)


def list_shards(filesystem, root: str) -> list[str]:
    # s3fs caches listings, so without this a long-running trainer would never see
    # shards uploaded after its first listing.
    filesystem.invalidate_cache(f"{root}/manifests")
    manifest_paths = filesystem.glob(f"{root}/manifests/*.json")

    shard_paths = []
    for manifest_path in manifest_paths:
        file_name = manifest_path.rsplit("/", 1)[1]  # "<shard_name>.json"
        shard_name = file_name.removesuffix(".json")
        shard_paths.append(_shard_path(root, shard_name))
    return sorted(shard_paths)


def read_shard(filesystem, shard_path: str) -> dict:
    shard_bytes = filesystem.cat_file(shard_path)
    with np.load(io.BytesIO(shard_bytes)) as npz_file:
        return {array_name: npz_file[array_name] for array_name in npz_file.files}


def save_checkpoint(filesystem, root: str, step: int, state: dict):
    buffer = io.BytesIO()
    torch.save(state, buffer)
    checkpoint_path = f"{root}/checkpoints/step_{step:08d}.pt"
    _write_file(filesystem, checkpoint_path, buffer.getvalue())

    # Pointer written last, same idea as the manifests: it never names a partial file.
    pointer = {"step": step, "path": checkpoint_path}
    _write_file(filesystem, f"{root}/checkpoints/latest.json", json.dumps(pointer).encode())


def load_latest_checkpoint(filesystem, root: str, device) -> dict | None:
    pointer_path = f"{root}/checkpoints/latest.json"
    filesystem.invalidate_cache(f"{root}/checkpoints")
    if (not filesystem.exists(pointer_path)):
        return None

    pointer = json.loads(filesystem.cat_file(pointer_path))
    checkpoint_bytes = filesystem.cat_file(pointer["path"])
    return torch.load(io.BytesIO(checkpoint_bytes), map_location=device)
