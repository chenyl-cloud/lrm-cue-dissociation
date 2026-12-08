#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export PYTHONDONTWRITEBYTECODE=1

sha256sum --strict --quiet --check SHA256SUMS
record="$PWD/experiments/arc-challenge-pilot"
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT
mkdir -- "$scratch/scoring"
ln -s -- "$record/design" "$record/inference" "$record/attribution.jsonl" "$scratch/"
manifest="$record/design/requests.jsonl"
python3 src/layout_check.py "$manifest" "$record/inference" "$scratch/layout-check.json"
cmp -- "$record/layout-check.json" "$scratch/layout-check.json"
python3 src/score.py prepare "$manifest" "$record/inference" "$scratch/scoring"
python3 src/score.py score "$manifest" "$record/inference" "$scratch/scoring" \
  --labels "$record/attribution.jsonl" > "$scratch/score.log"
python3 src/report.py "$scratch"
python3 src/check_results.py "$scratch"
python3 src/paired_exact.py "$scratch/scoring/questions.jsonl" "$scratch/scoring/paired-exact.tsv"

comparison_files=(blind.jsonl questions.jsonl decisions.jsonl summary.json behavior-80.tsv
                  paired-effects.tsv attribution-primary.tsv recount.json paired-exact.tsv)
for name in "${comparison_files[@]}"; do
  cmp -- "$record/scoring/$name" "$scratch/scoring/$name"
done
printf '%s\n' 'Verified release checksums and reproduced 10 archived analysis files.'
