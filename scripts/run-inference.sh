#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python="${1:-.venv/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/.cache/huggingface"
export CUDA_CACHE_PATH="$PWD/.cache/cuda"

record=experiments/arc-challenge-pilot
manifest="$record/design/requests.jsonl"
model=.cache/assets/model
out=.cache/replication/inference
mkdir -p -- .cache/replication "$HF_HOME" "$CUDA_CACHE_PATH"
exec 9>.cache/replication/.writer.lock
flock -n 9
"$python" src/fetch_assets.py --assets model --offline
revision=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["revision"])' "$record/model-registration.json")
args=("$manifest" "$model" "$out" --revision "$revision" --max-new-tokens 2048 --batch-size 8 --retry-errors)

if [[ ! -f "$out/layout-check.json" ]]; then
  remaining=$("$python" - "$manifest" "$out" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

manifest, output = map(Path, sys.argv[1:])
requests = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
if [row["condition"] == "none" for row in requests] != ([True] * 160 + [False] * 640):
    raise ValueError("The first 160 requests must be no-cue baselines")
remaining = 0
for row in requests[:160]:
    name = sha256(row["id"].encode()).hexdigest() + ".json"
    result = output / "records" / name
    if not result.is_file() or json.loads(result.read_bytes())["status"] == "error":
        remaining += 1
print(remaining)
PY
)
  if (( remaining > 0 )); then
    "$python" -u src/infer.py "${args[@]}" --limit "$remaining"
  fi
fi
"$python" src/layout_check.py "$manifest" "$out" "$out/layout-check.json"
"$python" -u src/infer.py "${args[@]}"
"$python" src/score.py prepare "$manifest" "$out" "$out/scoring"
