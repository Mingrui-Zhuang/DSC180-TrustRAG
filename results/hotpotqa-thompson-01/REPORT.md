# HotpotQA repair with Thompson sampling

On December 3, 2026, the authors’ `hotpotqa_ts` configuration scored 208 of 500 validation answers correct (41.6%). The reused baseline scored 179 (35.8%), and the LinUCB repeat run scored 202 (40.4%) on the same questions. The answer scorer credits a normalized response containing the reference answer.

| Run | Answers credited | RAGAS answer relevance | RAGAS faithfulness |
| --- | ---: | ---: | ---: |
| Baseline from the LinUCB repeat run | 179/500 (35.8%) | 27.89% | 69.21% |
| LinUCB repeat run | 202/500 (40.4%) | 30.45% | 71.28% |
| Thompson sampling | 208/500 (41.6%) | 32.43% | 71.48% |

Both policies used the same validation questions and reference answers in the same order. Thompson alone received credit on 18 questions and LinUCB alone on 12, a net difference of six answers. Each policy generated its own responses. The comparison describes one run per policy and cannot isolate the contribution of the diagnostic features. Both policies use a failure check to trigger repair. Thompson samples an action without using the per-question context vector and learns from a binary reward.

Training used 500 HotpotQA questions for two epochs with GPT-4o-mini. Both RAGAS metrics returned valid scores for all 500 Thompson validation responses. Table 1 of the paper reports 40.4% EM, 30.69% answer relevance and 71.52% faithfulness for Thompson on HotpotQA. [Paper, Table 1](https://raw.githubusercontent.com/mlresearch/v318/main/assets/hashemifar26a/hashemifar26a.pdf#page=4) · [Baseline and LinUCB repeat-run report](https://github.com/xibahbah/dsc180a-d2r-rag-reproduction/blob/main/results/hotpotqa-linucb-rerun-01/REPORT.md)

## Read the results

The original export uses **tab-separated** fields and one row per validation question. The `EM` column stores the authors’ per-answer score. The RAGAS means above come from a separate scoring step. [Download the per-question table](./bandit_eval_dataset.csv)

```python
import csv
from pathlib import Path

table = Path("results/hotpotqa-thompson-01/bandit_eval_dataset.csv")
with table.open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream, delimiter="\t"))
credited = sum(row["EM"].lower() == "true" for row in rows)
print(f"{credited}/{len(rows)} ({credited / len(rows):.1%})")
```
