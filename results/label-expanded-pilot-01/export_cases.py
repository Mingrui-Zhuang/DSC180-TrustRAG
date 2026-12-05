"""Project the three run files onto the validation fields used for scoring."""
import argparse
import json
from pathlib import Path



def indexed(path, key):
    records = {}
    with path.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            identifier = row[key]
            if identifier in records:
                raise ValueError(f"Duplicate {key} in {path}: {identifier}")
            records[identifier] = row
    return records


def export(run):
    drafts = indexed(run / "drafts/controlled_drafts.jsonl", "case_id")
    diagnoses = indexed(run / "verifier-diagnosis.jsonl", "case_id")
    predictions = indexed(run / "v1-seed180/validation.jsonl", "case_id")
    held_out = {k for k, row in diagnoses.items() if row["split"] == "validation"}
    if set(predictions) != held_out or len(held_out) != 300:
        raise ValueError("Expected exactly the 300 held-out cases")
    for key in sorted(held_out):
        draft, diagnosis, prediction = drafts[key], diagnoses[key], predictions[key]
        if any(diagnosis[field] != prediction[field] for field in ("condition", "question_id")):
            raise ValueError(f"Mismatched IDs or conditions for {key}")
        if draft["answer_status"] != "ok":
            raise ValueError(f"Inspect draft parsing for {key}")
        row = {k: diagnosis[k] for k in ("case_id", "question_id", "condition", "v0", "v1", "v1_overflow")}
        row["question"] = draft["question"]
        row["draft"] = draft["response"]
        for policy in ("without_label", "with_label"):
            result = prediction["variants"][policy]
            row[policy] = {k: result[k] for k in (
                "answer", "action_id", "input_tokens", "output_tokens", "replayed_seconds"
            )}
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    for row in export(args.run):
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
