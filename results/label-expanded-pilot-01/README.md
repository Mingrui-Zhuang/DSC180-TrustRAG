# Does an explicit diagnosis help select a repair?

With one supporting passage withheld, exact match rose from 26% for the draft to 37% without a label and 44% with a label. Keeping the draft scored highest in both complete conditions.

## Reproduce Tables 3–5

Run from the repository root. Use Python 3.11 and NumPy (the original training environment used 1.26.4). After installation, evaluation runs offline on CPU.

```bash
python3 -m venv /tmp/trustrag-eval
/tmp/trustrag-eval/bin/python -m pip install numpy==1.26.4
pilot=results/label-expanded-pilot-01
output=$(mktemp -d)
/tmp/trustrag-eval/bin/python "$pilot/evaluate.py" --out "$output"
diff -ru "$pilot/tables" "$output"
```

A successful comparison prints no differences. The script checks all 100 question triplets and the shared V1 repair decisions. It reads saved predictions without making model calls.

| Output under tables/ | Interpretation |
|---|---|
| table3_scores.csv | Normalized exact match and mean token F1 on a 0–100 scale, including unflagged drafts |
| table4_changes.csv | Repairs that gained or lost an exact match relative to the draft |
| table5_diagnoses.csv | Counts by verifier and predicted category |
| paired_em.csv | With-label minus without-label EM in percentage points and percentile intervals |
| actions.csv | Action disagreements, normalized answer disagreements and joint input overflows |
| costs.csv | Recorded token totals and mean replayed seconds per case |

## Design and data

We trained on 200 HotpotQA distractor questions and evaluated on 100 disjoint questions. Each question has clean, distractor and missing-support contexts. Both LinUCB policies used the same V1 gate and 11 repair options. One received five label coordinates and the other masked them. Two passes over 146 flagged training cases yielded 292 updates per policy (seed 180, alpha 2). V0 was evaluated for diagnosis only.

The paired bootstrap sorts question IDs and resamples 100 IDs with replacement 10,000 times using NumPy default_rng(180). Each draw keeps the three contexts together. The exploratory interaction subtracts the average label effect in the complete conditions from the missing-support effect. Intervals describe question variation for this fitted pair. Replayed times use saved measurements.

- cases.jsonl contains the 300 validation drafts, questions, diagnoses, final predictions, action IDs and costs. A null action means the draft was kept.
- references.json maps the 100 question IDs to the answer column of [HotpotQA, Yang et al. (2018)](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor). To reconstruct it, select id and answer from the validation Parquet file at this revision and restrict to question_id values in cases.jsonl. References are used only for scoring here.
- evaluate.py implements the [HotpotQA answer scoring rules](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py), including special handling for yes, no and noanswer.

## Export predictions from an existing run

From this directory, set RUN to a completed run containing drafts/controlled_drafts.jsonl, verifier-diagnosis.jsonl and v1-seed180/validation.jsonl. The exporter uses the Python standard library and joins on case_id.

```bash
exported=$(mktemp)
python3 export_cases.py "$RUN" > "$exported"
cmp cases.jsonl "$exported"
```

The comparison checks the archived run. Fresh model calls can produce different answers.
