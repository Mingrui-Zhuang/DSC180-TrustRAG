# RLSeek small-scale verification: plain CoT vs quote-first CoT

## Summary
In a smaller-scale verification experiment of *RLSeek: Evidence-Grounded Reasoning for RAG Hallucination Detection*, we tested whether asking a model to quote retrieved evidence before reasoning helps it detect hallucinations. We ran Qwen2.5-3B (`qwen2.5:3b`) locally with Ollama and evaluated both prompts on 60 responses from the RAGTruth test set (20 per task). Without additional training, the quote-first prompt increased per-sample span-level F1 from 19.4 (plain CoT) to 21.2 (quote-first), a gain of 1.8 points. The original paper's prompting-only experiment (Qwen2.5-7B) reports span-F1 rising from 16.2 (plain CoT) to 18.8 (quote-first), and RLSeek's RL-trained quote-first model reaches 57.5. The scores are not directly comparable: the paper uses dataset-level span-F1, this pilot uses per-sample span-F1, and the prompts here are our reconstruction (not the paper's Appendix B), adapted to RLSeek's reward parser. The direction matches the paper's, but with 60 examples per arm and a single run, a 1.8-point gap is within noise and should be read as suggestive, not conclusive.

**Relevance to TrustRAG:** this informs our decision to link each required fact to specific passages during verification. We keep drafts that already pass verification and recheck repaired answers once before deciding whether to abstain. These rules let us measure how often each repair fixes an error and how often it changes an answer that was already correct.

## Results (span-F1, 0-100 scale)

| Prompt | Span-F1 (this pilot, Qwen2.5-3B, per-sample) | Span-F1 (paper, Qwen2.5-7B, dataset-level) |
|---|---|---|
| Plain CoT, no training | 19.4 | 16.2 |
| Quote-first, no training | 21.2 | 18.8 |
| Quote-first + RL (RLSeek) | not run | 57.5 |

## Files
- `run_pilot.py`: builds the sample, runs both prompts, scores with RLSeek's `ragtruth_grpo.compute_score`
- `prompts/plain_cot.txt`, `prompts/quote_first.txt`: the exact prompts (`@@SRC@@` and `@@RESP@@` are filled in per example)
- `sample_ids.csv`: the 60 RAGTruth test response IDs with task labels, so the same 20 per task can be evaluated
- `results.csv`: mean span-F1 per prompt; `results_by_task.csv`: span-F1 per task
- `predictions.csv`: per-example raw model outputs and span-F1, for checking the scoring
- `requirements.txt`: Python dependencies

## Settings
- Model: `qwen2.5:3b` (Ollama), no fine-tuning
- Sampling: temperature 0.6, top_p 0.95, context 8192, max new tokens 3072, seed 0
- Data: RAGTruth test split, 20 responses each from Summary, QA, and Data2txt (seed 0)
- Metric: per-sample, character-level span-F1 on a 0-100 scale, computed with RLSeek's `ragtruth_grpo.compute_score`. Outputs without a parseable `{"hallucination list": [...]}` dict score 0.

## Dependencies
- Python 3.9+ and `pip install -r requirements.txt`
- [Ollama](https://ollama.com), running locally, with the model pulled
- The RAGTruth and RLSeek repos cloned next to `run_pilot.py`. Only `ragtruth_grpo.py` from RLSeek is used; verl does not need to be installed.

## Reproduce
```bash
git clone https://github.com/ParticleMedia/RAGTruth.git
git clone https://github.com/WaldenRUC/RLSeek.git
pip install -r requirements.txt
ollama pull qwen2.5:3b
python run_pilot.py --model qwen2.5:3b --n-per-task 20
```
This writes `sample_ids.csv`, `predictions.csv`, `results.csv`, and `results_by_task.csv`. Expect roughly an hour or more on a laptop. Because sampling uses temperature 0.6, small differences from the reported numbers are expected on rerun.

## Limitations
- Prompts are our reconstruction, not the paper's Appendix B wording.
- Per-sample span-F1 gives full credit for correctly predicting no hallucination, so it is not comparable to the paper's dataset-level span-F1.
- 60 examples per prompt and one run: the difference between prompts is not tested for significance.
- Prompting only: this pilot does not test the paper's main claim, that RL training with a quotation penalty produces the large gains.
