import hashlib
import json
import runpy
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import torch

from hotpot_answers import score_answer
from label_features import repair_required
from smoke_joint_verifier import LABELS, classify, pack_joint, read_jsonl

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo / "D2R-RAG"))
from src.entailment import EntailmentChecker
from src.patcher import BanditPatcher


def diagnose(draft, query_label):
    row = {
        **draft,
        "entailment_check": {**draft["entailment_check"], "query": query_label},
    }
    label, _ = BanditPatcher.get_failure_label(None, row)
    gate = bool(repair_required(row))
    if gate != (label != "NO_FAILURE"):
        raise RuntimeError(f"Gate and diagnosis disagree for {draft['case_id']}")
    return {"query": query_label, "label": label, "trigger": gate}


def main():
    pilot, metrics_file = map(Path, sys.argv[1:])
    cases_path = pilot / "prepared/draft_inputs.jsonl"
    audit_path = pilot / "prepared/audit.jsonl"
    drafts_path = pilot / "drafts/controlled_drafts.jsonl"
    cases = {r["case_id"]: r for r in read_jsonl(cases_path)}
    audit = {r["case_id"]: r for r in read_jsonl(audit_path)}
    drafts = {r["case_id"]: r for r in read_jsonl(drafts_path)}
    if len(cases) != 900 or cases.keys() != audit.keys() or cases.keys() != drafts.keys():
        raise SystemExit("Expected the same 900 IDs in all three files.")
    if not torch.cuda.is_available():
        raise SystemExit("Run inside a DSMLP GPU pod.")

    metrics = runpy.run_path(str(metrics_file))
    checker = EntailmentChecker(device="cuda")
    tokenizer = checker.tokenizer
    config = checker.nli_model.config
    limit = min(tokenizer.model_max_length, config.max_position_embeddings)

    fingerprint = hashlib.sha256()
    for source in (
        cases_path, audit_path, drafts_path, metrics_file, Path(__file__),
        repo / "reproduction/smoke_joint_verifier.py",
        repo / "reproduction/hotpot_answers.py",
        repo / "reproduction/label_features.py",
        repo / "D2R-RAG/src/entailment.py",
        repo / "D2R-RAG/src/patcher.py",
    ):
        fingerprint.update(hashlib.sha256(source.read_bytes()).digest())
    fingerprint.update(str(getattr(config, "_commit_hash", None)).encode())
    key = fingerprint.hexdigest()

    with sqlite3.connect(pilot / "verifier-checkpoint.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS provenance (signature TEXT PRIMARY KEY)")
        db.execute("CREATE TABLE IF NOT EXISTS cases (case_id TEXT PRIMARY KEY, result TEXT NOT NULL)")
        saved = db.execute("SELECT signature FROM provenance").fetchone()
        if saved and saved[0] != key:
            raise SystemExit("Verifier checkpoint belongs to different inputs or code.")
        db.execute("INSERT OR IGNORE INTO provenance VALUES (?)", (key,))
        db.commit()
        done = {row[0] for row in db.execute("SELECT case_id FROM cases")}
        print(f"GPU verifier limit={limit}, resuming at {len(done)}/900", flush=True)

        passage_cache = {}
        with torch.inference_mode():
            for case_id, case in cases.items():
                if case_id in done:
                    continue

                draft = drafts[case_id]
                meta = audit[case_id]
                question = case["question"]
                passages = case["passages"]
                expected = [
                    (p["passage_id"], f"{p['title']}\n{p['text']}") for p in passages
                ]
                observed = [(n["node_id"], n["text"]) for n in draft["retrieved_context"]]
                if draft.get("query", question) != question or observed != expected:
                    raise RuntimeError(f"Question or passage order mismatch for {case_id}.")

                raw = []
                for passage_id, text in observed:
                    cache_key = (meta["question_id"], passage_id)
                    if cache_key not in passage_cache:
                        ids = tokenizer.encode(text, question, truncation=False, verbose=False)
                        passage_cache[cache_key] = classify(checker, ids)
                    raw.append(passage_cache[cache_key])

                labels = [i for i, _ in raw]
                v0_query = LABELS[0 if 0 in labels else 1 if all(i == 1 for i in labels) else 2]
                if v0_query != draft["entailment_check"]["query"]:
                    raise RuntimeError(f"V0 cached label mismatch for {case_id}.")

                ids, full_tokens, retained = pack_joint(tokenizer, question, passages, limit)
                v1_id, v1_logits = classify(checker, ids)
                seen = {p["title"]: p["text"][:n] for p, n in zip(passages, retained)}
                result = {
                    "case_id": case_id,
                    "question_id": meta["question_id"],
                    "split": meta["split"],
                    "condition": meta["condition"],
                    "v0": diagnose(draft, v0_query),
                    "v1": diagnose(draft, LABELS[v1_id]),
                    "v0_passage_logits": [logits for _, logits in raw],
                    "v1_logits": v1_logits,
                    "v1_full_tokens": full_tokens,
                    "v1_used_tokens": len(ids),
                    "v1_overflow": full_tokens > limit,
                    "v1_retained_support": [
                        [s["title"], s["sent_id"]]
                        for s in meta["present_support_sentences"]
                        if s["text"] in seen.get(s["title"], "")
                    ],
                }
                if meta["split"] == "train":
                    result["draft_score"] = score_answer(
                        draft["raw_response"], meta["gold_answer"], metrics
                    )

                db.execute("INSERT INTO cases VALUES (?, ?)", (case_id, json.dumps(result)))
                db.commit()
                done.add(case_id)
                if len(done) % 50 == 0:
                    print(f"Verified {len(done)}/900", flush=True)

        results = [json.loads(r[0]) for r in db.execute("SELECT result FROM cases ORDER BY case_id")]

    output = pilot / "verifier-diagnosis.jsonl"
    temporary = output.with_suffix(".tmp")
    with temporary.open("w") as f:
        for row in results:
            print(json.dumps(row), file=f)
    temporary.replace(output)

    for split in ("train", "validation"):
        for condition in sorted({r["condition"] for r in results}):
            group = [r for r in results if (r["split"], r["condition"]) == (split, condition)]
            stats = Counter()
            for r in group:
                stats["V0_trigger"] += r["v0"]["trigger"]
                stats["V1_trigger"] += r["v1"]["trigger"]
                stats["trigger_changed"] += r["v0"]["trigger"] != r["v1"]["trigger"]
                stats["label_changed"] += r["v0"]["label"] != r["v1"]["label"]
                stats["V1_overflow"] += r["v1_overflow"]
            print(f"{split} {condition}: n={len(group)} {dict(stats)}")
    print(f"Verified {len(results)}/900 and saved {output}")


if __name__ == "__main__":
    main()
