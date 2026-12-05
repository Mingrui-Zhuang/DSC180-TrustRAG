"""Compare per-passage and joint query NLI on saved smoke cases."""

import json
import sys
from collections import Counter
from pathlib import Path

import torch

LABELS = ("ENTAILMENT", "NEUTRAL", "CONTRADICTION")


def read_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def pack_joint(tokenizer, question, passages, limit):
    bodies = [p["text"] for p in passages]

    def encode(parts):
        premise = "\n\n".join(
            f"{p['title']}\n{body}" for p, body in zip(passages, parts)
        )
        return tokenizer.encode(premise, question, truncation=False, verbose=False)

    full_ids = encode(bodies)
    full_length = len(full_ids)
    if full_length <= limit:
        return full_ids, full_length, [len(body) for body in bodies]

    ends = [
        [
            end for _, end in tokenizer(
                body, add_special_tokens=False,
                return_offsets_mapping=True, verbose=False,
            )["offset_mapping"]
        ]
        for body in bodies
    ]

    def encode_prefixes(kept):
        prefixes = []
        for body, offsets, count in zip(bodies, ends, kept):
            if count == len(offsets):
                prefixes.append(body)
            else:
                prefixes.append(body[:offsets[count - 1]] if count else "")
        return encode(prefixes), [len(prefix) for prefix in prefixes]

    if len(encode_prefixes([0] * len(bodies))[0]) > limit:
        raise ValueError("The question and four titles alone exceed the NLI token limit.")

    low, high = 0, max(map(len, ends))
    while low < high:
        middle = (low + high + 1) // 2
        kept = [min(middle, len(offsets)) for offsets in ends]
        if len(encode_prefixes(kept)[0]) <= limit:
            low = middle
        else:
            high = middle - 1

    kept = [min(low, len(offsets)) for offsets in ends]
    for i, offsets in enumerate(ends):
        candidate = kept.copy()
        if candidate[i] < len(offsets):
            candidate[i] += 1
            if len(encode_prefixes(candidate)[0]) <= limit:
                kept = candidate

    packed, retained = encode_prefixes(kept)
    return packed, full_length, retained


def classify(checker, ids):
    inputs = torch.tensor([ids], dtype=torch.long, device=checker.device)
    logits = checker.nli_model(inputs).logits[0].detach().cpu()
    return int(logits.argmax()), logits.tolist()


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "D2R-RAG"))
    from src.entailment import EntailmentChecker

    smoke = Path(sys.argv[1])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checker = EntailmentChecker(device=device)
    tokenizer = checker.tokenizer
    limit = min(tokenizer.model_max_length, checker.nli_model.config.max_position_embeddings)

    prepared = {r["case_id"]: r for r in read_jsonl(smoke / "prepared/draft_inputs.jsonl")}
    drafts = read_jsonl(smoke / "drafts/controlled_drafts.jsonl")
    results = []

    with torch.inference_mode():
        for draft in drafts:
            case_id = draft["case_id"]
            case = prepared[case_id]
            question = case["question"]
            passages = case["passages"]
            expected = [f"{p['title']}\n{p['text']}" for p in passages]
            observed = [n["text"] for n in draft["retrieved_context"]]
            if len(passages) != 4 or observed != expected:
                raise SystemExit(f"Evidence mismatch for {case_id}.")

            passage_inputs = [
                tokenizer.encode(text, question, truncation=False, verbose=False)
                for text in expected
            ]
            if any(len(ids) > limit for ids in passage_inputs):
                raise SystemExit(f"V0 input exceeds the model limit for {case_id}.")

            v0 = [classify(checker, ids) for ids in passage_inputs]
            ids = [label for label, _ in v0]
            if 0 in ids:
                v0_label = "ENTAILMENT"
            elif all(i == 1 for i in ids):
                v0_label = "NEUTRAL"
            else:
                v0_label = "CONTRADICTION"

            if v0_label != draft["entailment_check"]["query"]:
                raise SystemExit(f"V0 differs from the cached query check for {case_id}.")

            joint_ids, original_length, retained = pack_joint(
                tokenizer, question, passages, limit
            )
            label, logits = classify(checker, joint_ids)
            results.append({
                "case_id": case_id,
                "v0_label": v0_label,
                "v0_passage_labels": [LABELS[i] for i in ids],
                "v0_passage_logits": [score for _, score in v0],
                "v1_label": LABELS[label],
                "v1_logits": logits,
                "token_limit": limit,
                "full_joint_tokens": original_length,
                "used_joint_tokens": len(joint_ids),
                "overflow": original_length > limit,
                "retained": [
                    {"passage_id": p["passage_id"], "body_chars": count}
                    for p, count in zip(passages, retained)
                ],
            })

    conditions = {
        r["case_id"]: r["condition"] for r in read_jsonl(smoke / "gold_answers.jsonl")
    }
    destination = smoke / "verifier-query-smoke.jsonl"
    with destination.open("w") as f:
        for result in results:
            result["condition"] = conditions[result["case_id"]]
            print(json.dumps(result), file=f)

    print(f"Device={device} limit={limit} V0 matched={len(results)}/{len(drafts)}")
    for condition in sorted(set(conditions.values())):
        group = [r for r in results if r["condition"] == condition]
        print(
            condition,
            "V0", dict(Counter(r["v0_label"] for r in group)),
            "V1", dict(Counter(r["v1_label"] for r in group)),
            "overflow", sum(r["overflow"] for r in group),
        )
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
