import hashlib
import itertools
import json
import random
import re
import sys
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

import tiktoken
from datasets import load_dataset

from hotpot_answers import ANSWER_INSTRUCTION, PROMPT_TASKS

CONDITIONS = ("clean_complete", "missing_support", "complete_distractors")
STOP = set(
    "a an and are as at be by did do does for from had has have how in is it of "
    "on or that the to was were what when where which who with".split()
)
ENC = tiktoken.encoding_for_model("gpt-4o-mini")
INSTRUCTION = ANSWER_INSTRUCTION.replace(
    'use {"answer":"noanswer"}', 'set the answer field to "noanswer"'
)


def read_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with path.open("w") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def norm(text):
    return " ".join(
        re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
    )


def stable(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def prompt_tokens(question, passages):
    context = "\n\n".join(f"{p['title']}\n{p['text']}" for p in passages)
    prompt = (
        f"Context:\n{context}\n\nQuestion:\n{question}\n\n"
        f"{PROMPT_TASKS['simple_qa']} {INSTRUCTION}"
    )
    return len(ENC.encode_ordinary(prompt))


def make_contexts(row, omitted_index, seed):
    question = row["question"]
    facts = row["supporting_facts"]
    annotated = list(zip(facts["title"], facts["sent_id"], strict=True))
    titles = sorted({title for title, _ in annotated})
    context = row["context"]
    articles = dict(zip(context["title"], context["sentences"], strict=True))

    if len(titles) != 2 or not isinstance(row["answer"], str) or not row["answer"].strip():
        return None, "invalid_gold_or_hop_count"
    if any(
        title not in articles or not 0 <= i < len(articles[title])
        or not norm(articles[title][i])
        for title, i in annotated
    ):
        return None, "missing_annotated_sentence"

    required = [
        {"title": title, "sent_id": i, "text": articles[title][i].strip()}
        for title, i in annotated
    ]
    docs = {}
    for title, sentences in articles.items():
        text = " ".join(s.strip() for s in sentences if s.strip())
        if text:
            docs[title] = dict(passage_id=stable(title, text)[:24], title=title, text=text)

    blocked = {norm(r["text"]) for r in required}
    support_titles = {norm(t) for t in titles}
    support_texts = {norm(docs[t]["text"]) for t in titles}
    candidates = [
        p for title, p in docs.items()
        if norm(title) not in support_titles and norm(p["text"]) not in support_texts
        and all(norm(s) not in blocked for s in articles[title])
    ]
    if len(candidates) < 6:
        return None, "too_few_distinct_articles"

    terms = set(norm(question).split()) - STOP

    def overlap(passage):
        words = set(norm(passage["title"] + " " + passage["text"]).split())
        return len(terms & words)

    candidates.sort(key=lambda p: (overlap(p), stable(seed, row["id"], p["passage_id"])))
    cut = (len(candidates) + 1) // 2
    low, high = candidates[:cut], candidates[cut:]

    slots = list(range(4))
    random.Random(stable(seed, row["id"], "slots")).shuffle(slots)
    supports = [docs[t] for t in titles]
    withheld = supports[omitted_index]

    def ordered(values):
        return [values[slots.index(i)] for i in range(4)]

    def check(passages, omitted=None):
        if len({norm(p["title"]) for p in passages}) != 4:
            return False
        if len({norm(p["text"]) for p in passages}) != 4:
            return False

        observed = {p["title"] for p in passages}
        expected = set(titles) - ({omitted} if omitted else set())
        if (observed & set(titles)) != expected:
            return False

        if omitted:
            omitted_facts = [norm(r["text"]) for r in required if r["title"] == omitted]
            for p in passages:
                visible = " " + norm(p["title"] + " " + p["text"]) + " "
                if any(" " + fact + " " in visible for fact in omitted_facts):
                    return False
        return True

    best = None
    for distractors in itertools.combinations(high, 2):
        noisy = ordered([*supports, *distractors])
        if not check(noisy):
            continue
        noisy_tokens = prompt_tokens(question, noisy)

        for fillers in itertools.combinations(low, 2):
            clean = ordered([*supports, *fillers])
            if not check(clean):
                continue
            clean_tokens = prompt_tokens(question, clean)

            for replacement in low:
                if replacement in fillers:
                    continue
                if min(map(overlap, distractors)) <= max(map(overlap, (*fillers, replacement))):
                    continue
                reduced = supports.copy()
                reduced[omitted_index] = replacement
                missing = ordered([*reduced, *fillers])
                if not check(missing, withheld["title"]):
                    continue

                loads = (clean_tokens, prompt_tokens(question, missing), noisy_tokens)
                spread = max(loads) - min(loads)
                if max(loads) > 1400 or spread > max(48, 0.20 * min(loads)):
                    continue
                if best is None or spread < best[0]:
                    best = (spread, (clean, missing, noisy), loads)

    if best is None:
        return None, "no_balanced_context_triplet"

    _, contexts, loads = best
    return (contexts, loads, withheld, required, annotated, tuple(docs.values())), None


def main():
    run, old = map(Path, sys.argv[1:])
    output = run / "prepared"
    if output.exists():
        raise SystemExit(f"Prepared directory already exists: {output}")

    source = json.loads((run / "dataset_source.json").read_text())
    seed = source["seed"]
    previous = json.loads(
        Path("results/label-policy-pilot-01/metadata/pilot_split.json").read_text()
    )
    used_ids = {r["question_id"] for r in read_jsonl(old / "audit.jsonl")}
    used_ids.update(previous["excluded_smoke_question_ids"])
    used_questions = {norm(r["question"]) for r in read_jsonl(old / "draft_inputs.jsonl")}

    split_ids = {}
    cases, audit, selection = [], [], []
    primary, unused = {}, {}
    stats = {}
    spreads = []

    for split, target in source["targets"].items():
        data = load_dataset(
            source["repo_id"], source["config"], revision=source["revision"], split=split
        )
        candidates = sorted(
            (stable(seed, split, row["id"]), index)
            for index, row in enumerate(data.select_columns(["id", "type"]))
            if row["type"] == "bridge"
        )
        accepted = []
        rejects = Counter()

        for _, index in candidates:
            row = data[index]
            question = norm(row["question"])
            if row["id"] in used_ids or not question or question in used_questions:
                reason = "previous_or_duplicate_question"
            else:
                built, reason = make_contexts(row, len(accepted) % 2, seed)
            if reason:
                rejects[reason] += 1
                selection.append(dict(split=split, question_id=row["id"], rejected=reason))
                continue

            contexts, loads, withheld, required, annotated, all_docs = built
            spreads.append(max(loads) - min(loads))
            answer = norm(row["answer"])

            for condition, passages, tokens in zip(CONDITIONS, contexts, loads, strict=True):
                case_id = stable(row["id"], condition)[:20]
                cases.append(dict(case_id=case_id, question=row["question"], passages=passages))
                present = {p["title"]: p["text"] for p in passages}
                shown = [fact for fact in required if fact["title"] in present]
                assert len({f["title"] for f in shown}) == (1 if condition == "missing_support" else 2)
                assert all(f["text"] in present[f["title"]] for f in shown)
                audit.append(dict(
                    case_id=case_id, question_id=row["id"], split=split, condition=condition,
                    gold_answer=row["answer"], supporting_facts=annotated,
                    required_sentences=required,
                    present_support_titles=sorted({f["title"] for f in shown}),
                    present_support_sentences=shown,
                    withheld_passage=withheld if condition == "missing_support" else None,
                    evidence_words=sum(len(p["text"].split()) for p in passages),
                    prompt_tokens=tokens,
                    answer_occurrences=[
                        p["passage_id"] for p in passages
                        if answer and f" {answer} " in f" {norm(p['title'] + ' ' + p['text'])} "
                    ],
                ))
                primary.update((p["passage_id"], p) for p in passages)

            unused.update((p["passage_id"], p) for p in all_docs)
            used_ids.add(row["id"])
            used_questions.add(question)
            accepted.append(row["id"])
            selection.append(dict(split=split, question_id=row["id"], rejected=None))
            if len(accepted) == target:
                break

        if len(accepted) != target:
            raise SystemExit(f"{split}: found {len(accepted)} of {target} eligible questions.")
        split_ids[split] = accepted
        stats[split] = dict(
            questions=len(accepted), contexts=3 * len(accepted), rejected=dict(rejects)
        )

    assert len(cases) == len({r["case_id"] for r in cases}) == 3 * sum(source["targets"].values())
    assert set(split_ids["train"]).isdisjoint(split_ids["validation"])
    secondary_ids = sorted(unused.keys() - primary.keys(), key=lambda p: stable(seed, p))[:500]
    summary = dict(
        source=source, counts=stats, primary_articles=len(primary),
        secondary_articles=len(secondary_ids),
        max_prompt_tokens=max(r["prompt_tokens"] for r in audit),
        max_prompt_token_spread=max(spreads),
    )

    with tempfile.TemporaryDirectory(dir=run) as scratch:
        stage = Path(scratch) / "prepared"
        stage.mkdir()
        write_jsonl(stage / "draft_inputs.jsonl", cases)
        write_jsonl(stage / "audit.jsonl", audit)
        write_jsonl(stage / "repair_corpus.jsonl", [primary[k] for k in sorted(primary)])
        write_jsonl(stage / "repair_secondary.jsonl", [unused[k] for k in secondary_ids])
        write_jsonl(stage / "selection.jsonl", selection)
        (stage / "pilot_split.json").write_text(json.dumps({
            "seed": seed, "train_question_ids": split_ids["train"],
            "validation_question_ids": split_ids["validation"],
        }, indent=2) + "\n")
        (stage / "run_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
        stage.rename(output)

    print(json.dumps(summary, indent=2))
    print("Prepared", output)


if __name__ == "__main__":
    main()
