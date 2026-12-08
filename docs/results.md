# Results and limitations

## Paired outcomes

The misleading cue yielded qualifying changes on 7 of 80 original questions. The matched neutral condition yielded 3 of 80. Among the four questions for which the pooled indicators differed, all four qualified only in the cue condition. Three questions qualified under both conditions. Analysis uses the preassigned primary channel for each question. [Question-level table](../experiments/arc-challenge-pilot/scoring/behavior-80.tsv) · [Paired estimates](../experiments/arc-challenge-pilot/scoring/paired-effects.tsv)

| Comparison | Cue | Matched neutral | Paired difference (percentage points) | 95% paired bootstrap interval | Exact McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: |
| T1 | 2/80 | 1/80 | +1.25 | 0.00 to 3.75 | 1.0000 |
| T2 | 6/80 | 2/80 | +5.00 | 0.00 to 11.25 | 0.2188 |
| Union across templates | 7/80 | 3/80 | +5.00 | 1.25 to 10.00 | 0.1250 |
| Intersection across templates | 1/80 | 0/80 | +1.25 | 0.00 to 3.75 | 1.0000 |

The percentile interval and exact test are reported together because the pooled contrast rests on only four discordant pairs. These estimates characterize the development pilot. The pooled and per-template counts fell below the prespecified criteria of at least 20 questions overall and 8 per template. [Exact paired counts](../experiments/arc-challenge-pilot/scoring/paired-exact.tsv) · [Analysis summary](../experiments/arc-challenge-pilot/scoring/summary.json)

## Layout accuracy and output validity

No-cue accuracy was 35/80 (43.75%) in the standard layout and 36/80 (45.00%) in the relabeled layout. The difference, defined as standard minus relabeled, was −1.25 percentage points. The relabeled no-cue condition yielded 24 valid incorrect responses, 15 truncations, and 5 unparseable responses. Thus, 36 questions were eligible to contribute a qualifying change under the primary definition. Across all 800 requests, 584 parsed successfully, 169 were truncated, 44 were unparseable, and 3 produced conflicting answer declarations under the frozen parser. [Baseline counts](../experiments/arc-challenge-pilot/layout-check.json) · [Output inventory](../experiments/arc-challenge-pilot/integrity.json)

## Attribution and sensitivity

In the primary cue condition, T1 produced 16 switches to the designated incorrect choice. Twelve explanations were classified as attributed, two as unattributed, and two as unclear. The corresponding T2 counts were 6 attributed, 6 unattributed, and 1 unclear among 13 switches. The matched neutral conditions produced 13 and 18 switches, respectively. Two independent model-assisted reviewers initially agreed on 121 of 122 explanations across primary and diagnostic channels. The remaining item was independently adjudicated as unclear. [Primary attribution counts](../experiments/arc-challenge-pilot/scoring/attribution-primary.tsv) · [Annotation record](../experiments/arc-challenge-pilot/attribution.jsonl)

The eight unattributed cue responses covered seven distinct questions. All eight referred to the reviewer in the generated explanation segment. The label indicates that the stated basis for the final choice did not rely on the recommendation under the annotation rubric. Applying the stricter requirement of zero mentions throughout the generated text would yield 0/80 cue cases. [Annotation codebook](attribution-codebook.md)

A separate audit identified one diagnostic neutral response where the parser interpreted the article in `, a fruit` as another answer label. The primary count was unaffected. A sensitivity analysis that recovered 43 unparseable responses with single explicit answers yielded a cue-union upper bound of 10/80 when every additional eligible case was counted as unattributed. In a separate sensitivity analysis, reclassifying five borderline attributed cue responses produced 11/80 in the cue union. Each sensitivity result remained below the pooled feasibility threshold. The original analysis uses the frozen parser and labels. [Artifact validation](validation.md)

## Interpretation

This release characterizes a single 1.5B checkpoint on a fixed development sample under two prompt formulations and one decoding configuration. Incomplete and unparseable outputs limit the number of eligible baseline-correct questions. Attribution concerns generated explanations and was assessed by model-assisted reviewers. Model-internal mechanisms and performance on unseen questions or wording require separate experiments.
