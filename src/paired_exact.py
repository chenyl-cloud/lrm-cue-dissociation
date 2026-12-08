"""Report the exact two-sided McNemar test for the paired question outcomes."""

import argparse
import csv
import json
from math import comb
from pathlib import Path


def write_paired_tests(questions, output):
    with questions.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or len({row["question_id"] for row in rows}) != len(rows):
        raise ValueError("Expected one row per original question")

    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("comparison", "denominator", "cue_only", "neutral_only",
                         "both", "neither", "mcnemar_exact_p_two_sided"))
        for key in ("T1", "T2", "union", "intersection"):
            pairs = [(row[f"cue_{key}"], row[f"neutral_{key}"]) for row in rows]
            if any(type(flag) is not bool for pair in pairs for flag in pair):
                raise ValueError(f"Incomplete paired indicators for {key}")
            cue_only = pairs.count((True, False))
            neutral_only = pairs.count((False, True))
            discordant = cue_only + neutral_only
            tail = sum(comb(discordant, k) for k in range(min(cue_only, neutral_only) + 1))
            p_value = min(1.0, 2 * tail / 2**discordant)
            writer.writerow((key, len(pairs), cue_only, neutral_only,
                             pairs.count((True, True)), pairs.count((False, False)),
                             f"{p_value:.8f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_paired_tests(args.questions, args.output)
