# mario-world-model (pipeline test)

A minimal setup for testing an S3 → EC2 training pipeline before scaling up to a real
world model. Rollout workers write episodes to S3 as shards, and a trainer streams those
shards from S3 into an action-conditioned next-frame model. The two sides only
communicate through the bucket.

```
collect.py (CPU, N procs) --shards--> s3://bucket/run/ --stream--> train.py (GPU)
                                         checkpoints/ <--save------
```

| file | what |
|---|---|
| `env.py` | 64×64 grayscale env: a controllable square and a bouncing ball, with a sticky random policy |
| `collect.py` | rollout workers. Each shard is 80 episodes (~66 MB `.npz`), followed by a manifest |
| `world_model.py` | conv encoder → action embedding → decoder that predicts the next frame |
| `train.py` | streaming `IterableDataset`, training loop, checkpoints to the same root, auto-resume |
| `storage.py` | `fsspec` layer, so `./data` and `s3://bucket/prefix` behave the same way |
| `bench_read.py` | raw shard read throughput with no model, to isolate S3/network speed |

Layout under the root: `shards/*.npz`, `manifests/*.json` and `checkpoints/`. The trainer
only reads shards that have a manifest. Manifests are written after the upload finishes,
so a partial shard is never read.

## Run locally

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python collect.py --num-processes 2 --num-shards 5   # omit --num-shards to run forever
.venv/bin/python train.py --max-steps 2000                  # run in another terminal, in parallel
```

The trainer keeps re-listing the root, so it trains on shards that arrive while it runs.
Restarting it resumes from `checkpoints/latest.json`.

What to read in the log:
- `mse` vs `copy baseline`: the baseline predicts "next frame = last frame". When the
  model's MSE is well below it, the model has learned the dynamics.
- `data wait %`: the share of wall time spent waiting on the DataLoader. This is the
  number the pipeline test is about. The first log window always runs high because it
  includes worker startup.

## Run on AWS

1. **Bucket**: create it in the same region the instances will run in.
2. **IAM role** for the instances (attach it as an instance profile; `s3fs` picks up the
   credentials automatically, so no keys go on the box):
   ```json
   {"Version": "2012-10-17", "Statement": [
     {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": "arn:aws:s3:::BUCKET"},
     {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"], "Resource": "arn:aws:s3:::BUCKET/*"}
   ]}
   ```
3. **S3 gateway VPC endpoint** in the instances' VPC (it's free). Without it, traffic from
   a private subnet goes through a NAT gateway, which bills about $0.045/GB:
   ```bash
   aws ec2 create-vpc-endpoint --vpc-id vpc-XXX --service-name com.amazonaws.REGION.s3 \
       --route-table-ids rtb-XXX
   ```
4. **Collector**: a CPU instance, spot is fine (e.g. c7i.2xlarge):
   ```bash
   python collect.py --root s3://BUCKET/run1 --num-processes 8
   ```
   It prints upload MB/s per shard. More machines can write to the same root, because
   shard names include the hostname and a random id.
5. **Trainer**: a GPU instance (e.g. g5.xlarge / g6.xlarge on a Deep Learning AMI):
   ```bash
   python bench_read.py --root s3://BUCKET/run1 --concurrency 16   # raw S3 ceiling
   python train.py --root s3://BUCKET/run1 --num-workers 8
   ```
   Run `nvidia-smi -l 1` alongside it to watch GPU utilization.

If `data wait %` is high on the GPU box:
- If `bench_read.py` MB/s is low, the bottleneck is S3 or the network. Try bigger
  shards, more concurrency, or a larger instance (network bandwidth scales with size).
- If `bench_read.py` is fast but training still waits, the bottleneck is the DataLoader
  side. Raise `--num-workers` or move batch assembly off Python.

When you're done: stop the instances and run `aws s3 rm s3://BUCKET/run1 --recursive`.

## Mapping to the real world model

- Replace `BallEnv` with the real environment and `StickyRandomPolicy` with the real
  agent. The shard format of `frames` and `actions` per episode stays the same.
- Real frames are larger. Store them JPEG/PNG-encoded inside WebDataset `.tar` shards
  rather than as raw `uint8` arrays, and decode in the DataLoader workers.
- With several GPUs re-reading the same dataset, consider FSx for Lustre linked to the
  bucket, or the Mountpoint for S3 / S3 PyTorch connector.
- To close the loop (the policy improves from the model), have the collectors poll
  `checkpoints/latest.json`, the same way the trainer polls `manifests/`.
