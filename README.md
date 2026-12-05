# DSC180 Trustworthy RAG

UC San Diego DSC180A capstone project on failure diagnosis and repair in retrieval-augmented generation (RAG).

**Research question:** Under which evidence conditions does an explicit failure diagnosis help a RAG system choose a better repair when both policies use the same verification signals, repair actions, and budget settings?

## Project Google Doc

[Project document](https://docs.google.com/document/d/1ohdW_3jHLRIEzxRnfOUgj9z-SVmoA4Xx6PHHZ1OWyjs/edit?tab=t.7dyc803eynwn)

## Experiments

### D2R-RAG reproduction

We used the released D2R-RAG code to evaluate repair policies on 500 held-out HotpotQA fullwiki questions. In the repeat run, reference-answer containment rose from **35.8%** for the initial answers to **40.4%** with LinUCB and **41.6%** with Thompson sampling. The Thompson implementation also changes the reward, so this comparison reflects both reward and action selection.

- [Setup, dependencies, and run instructions](d2r-rag-reproduction/README.md)
- [Reproduction pipeline](d2r-rag-reproduction/docs/REPRODUCTION_PIPELINE.md)
- [Thompson sampling report](results/hotpotqa-thompson-01/REPORT.md)

This experiment measures reference-answer containment. The expanded pilot below uses normalized exact match and token F1.

### RLSeek prompting pilot

We used Qwen2.5-3B through Ollama to compare plain reasoning with a quote-first prompt on 60 RAGTruth responses, with 20 responses per task. Mean per-response span F1 rose from 19.4 to 21.2 on a 0–100 scale. This was a single prompting run without additional training. The published study aggregates span F1 differently, so the scores use different scales of aggregation.

[Prompts, runner, dependencies, and reproduction instructions](RLSeek_reproduction/README.md)

### RAG Error Classification (RAGEC)

We ran the released RAGEC pipeline on DragonBall-EN and archived the answer-judge outputs and predicted error labels. This run examines where failures are diagnosed in the RAG pipeline.

- [Setup and run instructions](rag-error-classification/README.md)
- [Saved DragonBall-EN results](rag-error-classification/outputs/dragonball/run0-dragon/)

### Expanded pilot on explicit failure labels

We trained on 200 HotpotQA distractor questions and evaluated on 100 disjoint questions. Each question appears under three controlled evidence conditions. Both LinUCB policies start from the same draft, use the same verifier to decide when to repair, and choose from the same 11 actions. One policy receives the predicted failure label. The other masks that label.

| Evidence condition | Draft exact match | Without label | With label |
| --- | ---: | ---: | ---: |
| Clean and complete | 61% | 59% | 58% |
| Complete with distractors | 57% | 54% | 54% |
| Missing support | 26% | 37% | 44% |
| **Overall** | **48%** | **50%** | **52%** |

The label-informed policy improved exact match by **7 percentage points under missing support** (paired bootstrap 95% CI 1 to 14). The overall difference was **2 points** (95% CI −0.33 to 4.33). These intervals describe variation across held-out questions for a single training seed. Keeping the original draft gave the highest exact match in both complete-evidence conditions.

## Reproduce the expanded pilot tables offline

From the repository root, use Python 3.11. Installing NumPy requires package access. Once installed, the evaluator runs on CPU from the saved predictions and references, with no API key, model download, or GPU.

```bash
python3.11 -m venv .venv-eval
.venv-eval/bin/python -m pip install numpy==1.26.4

pilot=results/label-expanded-pilot-01
output=$(mktemp -d)
.venv-eval/bin/python "$pilot/evaluate.py" --out "$output"
diff -ru "$pilot/tables" "$output"
```

A successful comparison prints no differences from `diff`. The evaluator checks all 100 held-out question triplets and regenerates six CSVs covering answer scores, repair gains and losses, verifier diagnoses, paired exact-match differences, action disagreements, and recorded costs.

## Repository guide

| Path | Contents |
| --- | --- |
| [`d2r-rag-reproduction/`](d2r-rag-reproduction/) | D2R-RAG source, reproduction scripts, setup instructions, and documentation |
| [`results/label-expanded-pilot-01/`](results/label-expanded-pilot-01/) | Evaluation script, saved predictions, references, run configuration, and expected tables |
| [`results/label-expanded-pilot-01/config/`](results/label-expanded-pilot-01/config/) | Pinned dataset source, split manifests, action calibration, and training configuration |
| [`d2r-rag-reproduction/patches/expanded-pilot.patch`](d2r-rag-reproduction/patches/expanded-pilot.patch) | Source changes used for the expanded pilot |
| [`RLSeek_reproduction/`](RLSeek_reproduction/) | Prompt files, pilot runner, dependencies, and reported span F1 |
| [`rag-error-classification/`](rag-error-classification/) | RAGEC code, setup instructions, and archived DragonBall-EN outputs |

The [expanded pilot README](results/label-expanded-pilot-01/README.md) documents the evaluation inputs, scoring rules, and how to export predictions from an existing run. Generating fresh predictions or training the policies requires the experiment environment, GPU resources, and model access. Fresh model calls can produce different answers.

## Related work and data

- **D2R-RAG** provides the repair policy and action space used in our reproduction. See the [reproduction README](d2r-rag-reproduction/README.md) for upstream attribution.
- **Doctor-RAG** diagnoses failures in agentic RAG trajectories and applies targeted repairs. Its approach motivates our study of explicit failure labels. [Paper](https://arxiv.org/abs/2604.00865v2) · [Authors' code](https://github.com/Fdioa/dr_rag_open)
- **HotpotQA** provides questions, reference answers, and annotated supporting facts. The expanded pilot uses a pinned revision of the [distractor configuration](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor).

