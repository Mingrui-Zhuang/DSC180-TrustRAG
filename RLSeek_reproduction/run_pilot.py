"""Pilot: plain CoT vs quote-first CoT on RAGTruth test, scored with RLSeek's reward code.
Usage: python run_pilot.py --model <tag from `ollama list`> [--n-per-task 20] [--seed 0]
Writes: sample_ids.csv, predictions.csv, results.csv, results_by_task.csv
"""
import argparse, importlib.util, json, random, requests
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--n-per-task", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ragtruth", default="RAGTruth/dataset")
ap.add_argument("--reward", default="RLSeek/verl/verl/utils/reward_score/ragtruth_grpo.py")
ap.add_argument("--prompts-dir", default="RLSeek")
ap.add_argument("--temperature", type=float, default=0.6)
ap.add_argument("--top-p", type=float, default=0.95)
ap.add_argument("--num-ctx", type=int, default=8192)
ap.add_argument("--max-tokens", type=int, default=3072)
a = ap.parse_args()

spec = importlib.util.spec_from_file_location("rg", a.reward)
rg = importlib.util.module_from_spec(spec); spec.loader.exec_module(rg)

load = lambda p: [json.loads(l) for l in open(p)]
sources = {s["source_id"]: s for s in load(f"{a.ragtruth}/source_info.jsonl")}
test = [r for r in load(f"{a.ragtruth}/response.jsonl") if r["split"] == "test"]
for r in test: r["task"] = sources[r["source_id"]]["task_type"]

rng = random.Random(a.seed)
sample = []
for t in ["Summary", "QA", "Data2txt"]:
    pool = sorted([r for r in test if r["task"] == t], key=lambda r: int(r["id"]))
    sample += rng.sample(pool, a.n_per_task)
pd.DataFrame([{"id": r["id"], "task": r["task"]} for r in sample]).to_csv("sample_ids.csv", index=False)

def source_text(s):
    si = s["source_info"]
    if s["task_type"] == "QA":
        return f"Question: {si['question']}\n{si['passages']}"
    return si if isinstance(si, str) else str(si)

templates = {"plain": open(f"{a.prompts_dir}/plain_cot.txt").read().strip(),
             "quote": open(f"{a.prompts_dir}/quote_first.txt").read().strip()}

def ask(prompt):
    r = requests.post("http://localhost:11434/api/chat", timeout=1800, json={
        "model": a.model, "stream": False,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"temperature": a.temperature, "top_p": a.top_p,
                    "num_ctx": a.num_ctx, "num_predict": a.max_tokens, "seed": a.seed}})
    return r.json()["message"]["content"]

rows = []
for arm in ["plain", "quote"]:
    for n, r in enumerate(sample, 1):
        src = source_text(sources[r["source_id"]])
        prompt = templates[arm].replace("@@SRC@@", src).replace("@@RESP@@", r["response"])
        out = ask(prompt)
        gt = str([{"start": l["start"], "end": l["end"]} for l in r["labels"]])
        ei = {"response": r["response"], "reference": src}
        try:
            res = rg.compute_score(out, gt, ei, add_penalty=False)
            ok = isinstance(res, dict) and res.get("format_error") != -1
            f1 = res["span_f1"] if ok else 0.0
        except Exception:
            f1 = 0.0  # unparseable output scores 0
        rows.append({"arm": arm, "id": r["id"], "task": r["task"], "span_f1": f1, "raw_output": out})
        print(arm, n, "/", len(sample), flush=True)
    pd.DataFrame(rows).to_csv("predictions.csv", index=False)

d = pd.DataFrame(rows)
summ = d.groupby("arm").agg(n=("id", "count"), span_f1=("span_f1", "mean"))
summ["span_f1"] = (summ["span_f1"] * 100).round(1)   # 0-100 scale
summ.to_csv("results.csv")
by_task = (d.pivot_table(index="task", columns="arm", values="span_f1") * 100).round(1)
by_task.to_csv("results_by_task.csv")
print(summ); print(by_task)
