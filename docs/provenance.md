# Provenance and licensing

## Sources

| Asset | Immutable revision | Upstream license |
| --- | --- | --- |
| Allen Institute for AI's ARC-Challenge training split | [`210d026faf9955653af8916fad021475a3f00453`](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| DeepSeek-R1-Distill-Qwen-1.5B checkpoint, tokenizer, and chat template | [`ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/tree/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562) | [Upstream MIT license](../licenses/DeepSeek-MIT.txt) |

The ARC questions and relevant derivatives retain their CC BY-SA 4.0 terms. The pilot filtered questions, relabeled and reordered choices, and appended neutral mentions or misleading recommendations to prompts. Cite Peter Clark et al., *Think You Have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge* (2018). Original training data and checkpoint weights are retrieved from their pinned upstream sources. The original software is available under MIT. The notice identifies the scope of the software grant and the terms attached to upstream material. [Software and data notices](../NOTICE.md) [ARC paper](https://arxiv.org/abs/1803.05457) · [Dataset file manifest](../experiments/arc-challenge-pilot/dataset-sources.json) · [Model file manifest](../experiments/arc-challenge-pilot/model-sources.json)

## Release lineage

The scientific data originate from the behavioral pilot archived in the initial release. The 800 raw response files, frozen prompts, sample manifests, inference configuration, primary behavior table, and bootstrap estimates remain byte-identical to the initial release. The annotation export changes only pseudonymous reviewer identifiers. Labels, original-language reasons, and adjudication stages are unchanged. The scoring summary therefore has a new annotation-file checksum. The raw inference configuration retains the digest of the historical generation script. The current inference script differs from it in the module description only. [Lineage checksums](../experiments/arc-challenge-pilot/release-lineage.json)

The design history retains superseded drafts that precede model generation. Setup logs and internal working documents are retained in the original research archive. Inference events, response records, environment, and dependency metadata accompany this release. The `SHA256SUMS` manifest covers the released files, and the verification command checks derived analysis files against the frozen data. [Artifact verification](reproduction.md) · [File formats](data-dictionary.md)
