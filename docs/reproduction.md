# Reproduction

## Verify the published analysis

Use Python 3.10 or later, Bash, and GNU coreutils under Linux or WSL. Run from the repository root.

```bash
bash scripts/verify.sh
```

The command checks release checksums and runs the analysis in a temporary directory. It compares the no-cue summary, eight scoring or reporting files, and the exact paired-test table byte-for-byte. It uses archived prompt, response, and annotation records. No GPU, model downloads, or Python package installation is needed.

## Recreate the sample and request design

Use the pinned training split and PyArrow 20.0.0. The asset fetcher verifies size and SHA-256 against the release manifests. The commands below generate a new sample and request tree under an ignored workspace.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install pyarrow==20.0.0
.venv/bin/python src/fetch_assets.py --assets dataset
train=.cache/assets/dataset/ARC-Challenge/train-00000-of-00001.parquet
.venv/bin/python src/design.py --sample-only "$train" .cache/sample
.venv/bin/python src/design.py "$train" .cache/design
diff -r experiments/arc-challenge-pilot/sample .cache/sample
diff -r experiments/arc-challenge-pilot/design .cache/design
```

For another reconstruction, use fresh directories or the same output paths with identical expected inputs. [Design specification](methods.md) · [Source revisions and rights](provenance.md)

## Regenerate model outputs

The recorded run used Python 3.10.12, torch 2.8.0+cu128, Transformers 4.55.4, and an NVIDIA GeForce RTX 5060 Laptop GPU. Use a CUDA-capable Linux or WSL environment with BF16 support. Set aside storage for the 3.55 GB checkpoint and the pinned Python dependencies. The regeneration writes a new inference run under `.cache/`. Seed, batching, and generation settings match the pilot. Hardware and backend differences may change generated tokens. [Environment capture](../experiments/arc-challenge-pilot/environment.json) · [Exact run configuration](../experiments/arc-challenge-pilot/inference/config.json)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install 'torch==2.8.0+cu128' \
  --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r experiments/arc-challenge-pilot/requirements.lock
.venv/bin/python src/fetch_assets.py --assets model
bash scripts/run-inference.sh .venv/bin/python
```

The runner completes the 160 no-cue requests and records layout accuracy before proceeding to the other 640 requests. It resumes the same run when the input and configuration fingerprints agree. It writes a new blinded packet to `.cache/replication/inference/scoring/blind.jsonl`. After fresh annotations have been produced for the new responses, save them as `.cache/replication/attribution.jsonl` and run the scoring command below. Published scores can be verified from the original responses and original annotation judgments using the offline command above. [PyTorch release-specific installation guidance](https://pytorch.org/get-started/previous-versions/) · [Attribution codebook](attribution-codebook.md)

```bash
python3 src/score.py score experiments/arc-challenge-pilot/design/requests.jsonl \
  .cache/replication/inference .cache/replication/scoring \
  --labels .cache/replication/attribution.jsonl
```
