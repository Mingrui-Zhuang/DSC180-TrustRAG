"""Regenerate the expanded pilot tables from the released validation cases."""
import argparse
import csv
import json
import re
import string
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CONDITIONS = ("clean_complete", "complete_distractors", "missing_support")
POLICIES = ("without_label", "with_label")
LABELS = ("NO_FAILURE", "INSUFFICIENT_EVIDENCE_FAILURE", "WRONG_RESPONSE_FAILURE", "WRONG_PREDICATE_FAILURE")


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def score(answer, reference):
    """HotpotQA normalized EM and token F1, including special answers."""
    answer, reference = normalize(answer), normalize(reference)
    em = int(answer == reference)
    if not em and {answer, reference} & {"yes", "no", "noanswer"}:
        return em, 0.0
    left, right = answer.split(), reference.split()
    overlap = sum((Counter(left) & Counter(right)).values())
    return em, 2 * overlap / (len(left) + len(right)) if overlap else 0.0


def load():
    gold = json.loads((ROOT / "references.json").read_text())
    cases = {}
    for line in (ROOT / "cases.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = row["question_id"], row["condition"]
        if key in cases:
            raise ValueError(f"Repeated pair {key}")
        for policy in POLICIES:
            result = row[policy]
            triggered = result["action_id"] is not None
            if triggered != row["v1"]["trigger"] or (not triggered and result["answer"] != row["draft"]):
                raise ValueError(f"Inconsistent repair decision for {key}")
        cases[key] = row
    expected = {(q, c) for q in gold for c in CONDITIONS}
    if len(gold) != 100 or set(cases) != expected or len({r["case_id"] for r in cases.values()}) != 300:
        raise ValueError("Expected 100 complete matched triplets")
    rows = [[cases[q, c] for c in CONDITIONS] for q in sorted(gold)]
    scores = []
    for triplet in rows:
        for row in triplet:
            answers = [row["draft"]] + [row[p]["answer"] for p in POLICIES]
            scores.append([score(a, gold[row["question_id"]]) for a in answers])
    return rows, np.array(scores).reshape(100, 3, 3, 2)


def write(folder, name, header, records):
    with (folder / (name + ".csv")).open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(records)


def evaluate(folder):
    rows, scores = load()
    folder.mkdir(parents=True, exist_ok=True)
    performance, changes, diagnoses, actions = [], [], [], []
    for index, condition in enumerate((*CONDITIONS, "overall")):
        if condition == "overall":
            group = [r for triplet in rows for r in triplet]
            values = scores.reshape(-1, 3, 2)
        else:
            group = [triplet[index] for triplet in rows]
            values = scores[:, index]
        means = values.mean(axis=0).T.flatten() * 100
        performance.append([condition] + [f"{x:.2f}" for x in means])
        flags = np.array([r["v1"]["trigger"] for r in group])
        draft = values[:, 0, 0]
        counts = [condition, flags.sum(), int(draft[flags].sum())]
        for policy_index in (1, 2):
            change = values[:, policy_index, 0] - draft
            counts.extend([(change > 0).sum(), (change < 0).sum()])
        changes.append(counts)
        for version in ("v0", "v1"):
            labels = Counter(r[version]["label"] for r in group)
            if set(labels) - set(LABELS):
                raise ValueError(f"Unexpected category in {labels}")
            diagnoses.append([condition, version] + [labels[k] for k in LABELS])
        pairs = [(r["without_label"], r["with_label"]) for r in group]
        actions.append([condition, sum(a["action_id"] != b["action_id"] for a, b in pairs),
                        sum(normalize(a["answer"]) != normalize(b["answer"]) for a, b in pairs),
                        sum(r["v1_overflow"] for r in group)])
    write(folder, "table3_scores", ["condition"] + [f"{m}_{p}" for m in ("em", "f1")
          for p in ("draft", *POLICIES)], performance)
    write(folder, "table4_changes", ["condition", "flagged", "correct_flagged", "fix_without",
          "harm_without", "fix_with", "harm_with"], changes)
    write(folder, "table5_diagnoses", ["condition", "verifier", *LABELS], diagnoses)
    write(folder, "actions", ["condition", "different_actions", "different_answers", "overflow"], actions)
    costs = []
    for policy in POLICIES:
        results = [row[policy] for triplet in rows for row in triplet]
        tokens = sum(r["input_tokens"] + r["output_tokens"] for r in results)
        seconds = sum(r["replayed_seconds"] for r in results) / len(results)
        costs.append([policy, tokens, f"{seconds:.4f}"])
    write(folder, "costs", ["policy", "total_tokens", "mean_replayed_seconds"], costs)

    # Each draw keeps all three conditions and both policies for a question together.
    difference = scores[:, :, 2, 0] - scores[:, :, 1, 0]
    interaction = difference[:, 2] - difference[:, :2].mean(axis=1)
    effects = np.column_stack((difference, difference.mean(axis=1), interaction))
    samples = np.random.default_rng(180).integers(100, size=(10000, 100))
    bounds = np.percentile(effects[samples].mean(axis=1) * 100, [2.5, 97.5], axis=0)
    intervals = []
    for i, name in enumerate((*CONDITIONS, "overall", "missing_minus_mean_complete")):
        intervals.append([name, f"{100 * effects[:, i].mean():.3f}",
                          f"{bounds[0, i]:.3f}", f"{bounds[1, i]:.3f}"])
    write(folder, "paired_em", ["contrast", "points", "lower95", "upper95"], intervals)
    print((folder / "table3_scores.csv").read_text())
    print((folder / "paired_em.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "tables")
    evaluate(parser.parse_args().out)
