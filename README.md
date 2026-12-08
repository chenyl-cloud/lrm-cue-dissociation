# Misleading Cues in a Reasoning Model

[中文概览](README.zh-CN.md) · [Methods](docs/methods.md) · [Results](docs/results.md) · [Reproduction](docs/reproduction.md)

This repository contains a behavioral pilot on how misleading answer cues affect a reasoning model when answer content, option labels, and row positions can be distinguished. It includes 80 ARC-Challenge development questions, 800 model responses, a blinded attribution record, and code for regenerating the analysis.

The cue condition produced qualifying answer changes on **7 of 80 questions**, compared with **3 of 80** for matched neutral prompts. The paired difference was **5.00 percentage points** (95% percentile bootstrap interval, **1.25 to 10.00**). The two prompt templates produced 2 and 6 qualifying changes, respectively. Both the pooled and per-template counts fell below the prespecified feasibility thresholds for an activation-intervention study. The release therefore reports the behavioral pilot. [Results and limitations](docs/results.md)

## Verify the archived analysis

Run this command from a Linux or WSL checkout with Python 3.10 or later, Bash, and GNU coreutils. The verification uses archived model responses and runs on CPU without package installation.

```bash
bash scripts/verify.sh
```

## Repository contents

| Path | Contents |
| --- | --- |
| [`docs/methods.md`](docs/methods.md) | Sampling, layout construction, controls, annotation, and analysis |
| [`docs/results.md`](docs/results.md) | Paired results, sensitivity analyses, and interpretation |
| [`docs/reproduction.md`](docs/reproduction.md) | Offline verification and procedures for rerunning inference |
| [`docs/data-dictionary.md`](docs/data-dictionary.md) | File formats, record identifiers, joins, and denominators |
| [`experiments/arc-challenge-pilot/`](experiments/arc-challenge-pilot) | Frozen prompts, outputs, annotations, tables, and run metadata |
| [`src/`](src) and [`scripts/`](scripts) | Design, inference, scoring, and artifact verification |
| [`docs/provenance.md`](docs/provenance.md) | Dataset and model revisions, integrity checks, and licensing |


## Verification coverage

The CPU replay verifies the archive and regenerates the scoring tables from the recorded responses. The separate CUDA workflow regenerates model responses from the pinned checkpoint under the documented decoding settings. Attribution was model-assisted and is described in the methods. [Reproduction](docs/reproduction.md)

## Citation and reuse

Cite the [exact release](https://github.com/chenyl-cloud/lrm-cue-dissociation/releases/tag/v1.1.1) using the [citation metadata](CITATION.cff). See the [software and research artifact notices](NOTICE.md) for source attribution and applicable licenses.
