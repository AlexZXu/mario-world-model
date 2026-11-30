# Sharded collection and training on AWS

The simulator runs on a CPU machine in AWS. It publishes complete trajectory shards to S3 and deletes verified local scratch. A GPU machine trains from an immutable snapshot using a bounded download cache. No recordings pass through your laptop. This trains V (the vision VAE); M and C are not implemented.

## 1. AWS resources

Create a private S3 bucket in the same region as your instances. Use a fresh prefix for each collection, for example `s3://YOUR_BUCKET/mario/run-001`. Keep objects under published snapshot prefixes immutable; enabling bucket versioning is useful additional protection.

Launch an Ubuntu x86-64 CPU instance for collection (start with 8 vCPUs and 32 GiB RAM), and later a GPU instance such as `g5.2xlarge` using a current NVIDIA CUDA PyTorch Deep Learning AMI. Select a PyTorch version satisfying `torch>=2.6,<3`. The GPU instance can remain stopped until data is ready. Use On-Demand for the initial validation.

Attach EC2 instance roles instead of copying AWS keys:

- Collector: `s3:PutObject`, `s3:GetObject` on the dataset prefix. Upload verification reads the object back.
- Trainer: `s3:GetObject` on the dataset prefix; `s3:PutObject`, `s3:GetObject` on a checkpoint prefix.
- `s3:ListBucket` scoped to the relevant prefixes for CLI listing/sync. For large multipart uploads, allow `s3:AbortMultipartUpload` on the upload prefixes. Add appropriate KMS permissions if you use a customer-managed encryption key.

Allow SSH from your IP, and provide connectivity to S3 (internet access or an S3 gateway endpoint). Install AWS CLI v2 on both machines for the commands below. The Python code uses boto3 and the instance role automatically.

Size disk from a small pilot, not just the episode count. Collector scratch holds at most one shard's recordings plus its ZIP (roughly two copies) and logs. `--episodes-per-shard` and `--frames` bound that scratch. GPU cache space is at most `--cache-shards` times the largest shard size, plus checkpoints/environment. ZIPs store compressed PNGs without recompressing them. They include every original frame, even if training uses stride 4. You can lower episodes per shard if a shard is too large.

AWS references: [G5 instances](https://aws.amazon.com/ec2/instance-types/g5/), [PyTorch DLAMI](https://docs.aws.amazon.com/dlami/latest/devguide/tutorial-pytorch.html), [EC2 roles and S3](https://repost.aws/knowledge-center/ec2-instance-access-s3-bucket), [AWS CLI S3 commands](https://docs.aws.amazon.com/cli/latest/userguide/cli-services-s3-commands.html).

## 2. Build on the CPU collector

Clone/copy this repository to the instance, then run from its root. Do not copy the Mac executable or virtual environment.

```sh
sudo apt update
sudo apt install -y build-essential cmake pkg-config python3-venv libsdl2-dev libsdl2-image-dev libsdl2-ttf-dev libsdl2-mixer-dev
cmake -S mario-recreation -B mario-recreation/build -DCMAKE_BUILD_TYPE=Release
cmake --build mario-recreation/build -j 8
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r vision/requirements-aws.txt
mkdir -p "$HOME/mario-work"
```

The collector uses the simulator's headless mode. It needs no display or GPU. The shard module currently imports PyTorch; a CPU PyTorch installation is sufficient on this machine.

Start with a pilot using a separate work directory and destination prefix, e.g. 10 episodes per level and 360 frames. For a larger run:

```sh
python vision/tools/collect_shards.py \
  --work "$HOME/mario-work/run-001" \
  --destination s3://YOUR_BUCKET/mario/run-001 \
  --episodes 100 \
  --episodes-per-shard 8 \
  --frames 1800 \
  --workers 8 \
  --stride 4
```

`--episodes` is per level; by default all 32 levels are collected. `--levels 1-1 1-2` limits the levels. Collection cycles through levels one shard at a time, with episodes within each shard collected in parallel. No separate `prepare` or `pack` command is needed.

Each shard contains original `steps.jsonl`, all PNGs, simulator provenance manifests, and sampled frame indices. Whole episodes are assigned to train/validation/test by a stable hash of their visual trajectory (approximately 70/15/15). Identical visual episodes cannot cross splits. Exact visual duplicates are indexed once within a shard; cross-shard duplicates remain in their original split. Unlike the old preparation method, tiny collections are not guaranteed to populate every split or every level in every split. Collect more episodes when train/val/test is empty and inspect level coverage before comparing models.

After upload, the collector downloads and hashes the remote bytes as a stream. Only after the shard and its snapshot are verified does it commit `progress.json` and remove local recordings. This adds a verification read but no second local copy of the uploaded file. On failure, pending local data remains until a retry. Re-run the same command and work directory to resume: completed shards are skipped; an unfinished shard is regenerated. Keep `progress.json` on persistent storage. Each work directory supports one collector; use separate prefixes/work directories for independent jobs.

Every successful shard prints a new immutable snapshot URI:

```text
s3://YOUR_BUCKET/mario/run-001/snapshot-000400-<fingerprint>.json
```

Choose a snapshot with enough episodes in every required split. Training can start while collection continues, but that training run never adopts later snapshots automatically.

## 3. Train on the GPU instance

Copy the same code revision to the GPU instance. Activate the PyTorch environment using the selected AMI's instructions, then run from the repository root:

```sh
python -m pip install -r vision/requirements-aws.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
mkdir -p "$HOME/mario-data" "$HOME/mario-runs"
aws s3 cp s3://YOUR_BUCKET/mario/run-001/SNAPSHOT_NAME.json "$HOME/mario-data/snapshot.json"
```

Both CUDA checks should print `True` for the cloud BF16 configuration. Only the small snapshot is explicitly downloaded; the loader fetches ZIP shards as needed. Use an empty, dedicated cache directory (not the old packed `.npy` cache). Run training in `tmux` or a supervised service.

First validate a small run, writing to a separate output directory:

```sh
python -m vision train \
  --config vision/configs/cloud.json \
  --manifest "$HOME/mario-data/snapshot.json" \
  --cache "$HOME/mario-data/shard-cache" --cache-shards 3 \
  --output "$HOME/mario-runs/smoke" \
  --device cuda --workers 0 --epochs 1 --max-batches 10
```

`--max-batches` caps training only; validation still traverses the snapshot's validation split. Use a small pilot snapshot for this check. Start with zero loader workers to avoid competing shard fetches; benchmark additional workers after validating throughput.

For the actual run, remove the smoke limits and use a fresh output:

```sh
python -m vision train \
  --config vision/configs/cloud.json \
  --manifest "$HOME/mario-data/snapshot.json" \
  --cache "$HOME/mario-data/shard-cache" --cache-shards 3 \
  --output "$HOME/mario-runs/vae" \
  --device cuda --workers 0
```

Frames are shuffled within shuffled shard visits. Level balancing includes all sampled frames and repeats visits for shorter levels. `--uniform-sampling` uses each sampled frame once before DDP padding. The next shard is prefetched with one background downloader. Cache eviction and reads use a shared file lock, so workers/ranks cannot delete a shard during a read. Downloads and cache reads are serialized by this lock; this prioritizes bounded storage and correctness over maximum network concurrency. Metadata memory holds two shard indices per dataset/process, plus the small snapshot and sampling plan; it does not hold a global frame index or epoch batch list. More workers multiply metadata memory and may increase cache churn. DDP workers on the same machine can share the cache.

Cache limits are in **shard slots**, not bytes. Use a dedicated trusted cache; downloads are verified by SHA-256 before admission, and existing cache files are reused. Keep checkpoints on EBS; disposable instance-store cache can be refetched.

The cloud defaults are starting hyperparameters, not a validated training budget. Adjust epochs, warmup, and decay steps to your actual frame count and inspect validation reconstructions, especially Mario/enemies. This implementation has local CPU tests; validate CUDA/NCCL and throughput on your actual instance.

## 4. Checkpoints, evaluation, and future data

The trainer writes `last.pt`, `best.pt`, `history.jsonl`, and validation previews locally. It does **not** automatically upload checkpoints. Back up completed runs using:

```sh
aws s3 sync "$HOME/mario-runs/vae" s3://YOUR_BUCKET/mario/checkpoints/vae --exclude '*.tmp'
```

For a running job, periodically copy an atomic `last.pt` to a separate local backup directory and upload that stable copy; a multi-file sync during training is not a transactional snapshot. In particular, do not rely on a final upload when using Spot. Keep the chosen dataset snapshot and exact code revision with the run.

To resume, repeat the original training command with the same snapshot, options and world size, adding:

```sh
--resume "$HOME/mario-runs/vae/last.pt" --epochs 200
```

The output must be the restored checkpoint's containing directory. The cache may be empty; missing shards are downloaded again. A changed snapshot fingerprint is rejected. A newer snapshot requires a new run, not an exact resume.

Evaluate after selecting your model using validation:

```sh
python -m vision evaluate \
  --manifest "$HOME/mario-data/snapshot.json" \
  --cache "$HOME/mario-data/shard-cache" --cache-shards 3 \
  --checkpoint "$HOME/mario-runs/vae/best.pt" \
  --split test --device cuda --output "$HOME/mario-runs/test-evaluation"
```

The archive retains complete actions, terminal/truncation flags, state, and dense RGB for future M training. Direct `encode` on sharded snapshots is not implemented: for the existing dense exporter, download/extract recordings into distinct shard directories and prepare a legacy manifest. A future bounded dense-export path can consume those same archives without recollecting data.

Stop idle compute instances when finished and retain the S3 data/checkpoints you need. EBS/S3 storage remains billable. No AWS resources are created by these scripts.
