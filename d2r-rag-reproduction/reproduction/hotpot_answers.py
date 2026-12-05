"""Parse and score structured HotpotQA answers."""

import json
import re


ANSWER_INSTRUCTION = (
    'Return one JSON object with a single string field named "answer". '
    'Use the shortest answer supported by the supplied context. '
    'If the context is insufficient, use {"answer":"noanswer"}. '
    'Return only the JSON object.'
)

ABSTENTIONS = {"noanswer", "no answer", "insufficient evidence", "i dont know"}


def parse_answer(raw: str | None) -> tuple[str, str]:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return "", "empty"
    if not isinstance(raw, str):
        return "", "unparseable"

    raw = raw.strip()
    fenced = re.fullmatch(r"```json[ \t]*\r?\n(.*?)\r?\n```", raw, re.IGNORECASE | re.DOTALL)
    if fenced:
        raw = fenced.group(1)

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return "", "unparseable"
    if not isinstance(payload, dict) or not isinstance(payload.get("answer"), str):
        return "", "unparseable"

    answer = payload["answer"].strip()
    return (answer, "ok") if answer else ("", "empty")


def score_answer(raw: str | None, gold: str, hotpot_metrics: dict) -> dict:
    answer, status = parse_answer(raw)
    normalize = hotpot_metrics["normalize_answer"]
    if status == "ok":
        normalized = normalize(answer)
        if normalized in ABSTENTIONS and normalized != normalize(gold):
            status = "abstention"

    em = 0
    f1 = 0.0
    if status == "ok":
        em = int(hotpot_metrics["exact_match_score"](answer, gold))
        f1 = hotpot_metrics["f1_score"](answer, gold)[0]
    return {"answer": answer, "status": status, "em": em, "f1": f1}

PROMPT_TASKS = {
    "simple_qa": "Answer the question using only the supplied context.",
    "paraphrase_qa": "Paraphrase the question internally for clarity, then answer using only the supplied context.",
    "simplify_qa": "Simplify the question internally without changing its meaning, then answer using only the supplied context.",
}


def configure_structured_prompts(rag):
    from llama_index.core import PromptTemplate

    instruction = ANSWER_INSTRUCTION.replace(
        'use {"answer":"noanswer"}', 'set the answer field to "noanswer"'
    )
    prompts = {
        name: (
            "Context:\n{context_str}\n\n"
            "Question:\n{query_str}\n\n"
            f"{task} {instruction}"
        )
        for name, task in PROMPT_TASKS.items()
    }
    current = rag.kwargs["prompts"]
    if all(current.get(name) == prompt for name, prompt in prompts.items()):
        return

    templates = {name: PromptTemplate(prompt) for name, prompt in prompts.items()}
    for key, engine in rag.query_engines.items():
        name = key.split("_", 3)[-1]
        if name in templates:
            engine.update_prompts({"response_synthesizer:text_qa_template": templates[name]})
    rag.kwargs["prompts"] = {**current, **prompts}


def query_structured_answer(
    rag, question, *, consistency_check=False, entailment_check=False, **kwargs
):
    configure_structured_prompts(rag)
    result = rag.query_shortanswer(
        question, consistency_check=False, entailment_check=False, **kwargs
    )
    raw = result["response"]
    answer, status = parse_answer(raw)
    result.update(response=answer, raw_response=raw, answer_status=status)

    if consistency_check and rag.knowledge_graph:
        result["consistency_check"] = rag.knowledge_graph.consistency_check(answer)
    if entailment_check:
        result["entailment_check"] = rag.entailment_checker.check(
            question, answer, result["retrieved_context"]
        )
    return result
