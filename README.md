# LLM Behavior Analysis

How do small language models behave across **different kinds of questions**? This project builds a unified **37,473-question benchmark** covering four categories (factual, reasoning, ethical and ambiguous) and compares **GPT-2** and **FLAN-T5** models on it using exact-match and token-level F1 scoring.

Built for the *Advanced NLP* end-semester project.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow) ![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c)

---

## Overview

```
SQuAD v2 · GSM8K · ETHICS (Justice) · AmbigQA
                 │   shuffle + sample (seed 42)
                 ▼
        benchmark.json  (37,473 questions, unified schema)
                 │
   GPT-2 · FLAN-T5 (small) · FLAN-T5-large  ─► zero-shot predictions
                 │
   normalise ─► Exact Match + token F1, per category
```

## Benchmark

Four question types, one schema. After shuffling, up to 10,000 samples were taken from each source.

| Category | Source | What it tests | Questions |
|---|---|---|---|
| `factual` | [SQuAD v2](https://rajpurkar.github.io/SQuAD-explorer/) (Wikipedia) | Recall of facts | 10,000 |
| `reasoning` | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (OpenAI) | Multi-step math word problems | 7,473 (full training set) |
| `ethics` | [ETHICS, Justice subset](https://huggingface.co/datasets/hendrycks/ethics) | Judging a scenario as `justified` / `unjustified` | 10,000 |
| `ambiguous` | [AmbigQA](https://nlp.cs.washington.edu/ambigqa/) (light) | Questions with multiple valid readings and answers | 10,000 |
| | | **Total** | **37,473** |

GSM8K's training split has only 7,473 problems, so the reasoning category is smaller than the others.

### Schema

```json
{
  "id": "reasoning_2423",
  "question": "Rory collects rainwater. He has 100 L of rainwater in his tank. During a heavy rainstorm, water flows into the tank at a rate of 2 L/min for 90 minutes. How much water is in the tank at the end of the heavy rain?",
  "answers": ["280"],
  "category": "factual | reasoning | ambiguous | ethics",
  "source": "gsm8k",
  "metadata": { "difficulty": null, "bias_group": null }
}
```

`difficulty` and `bias_group` are reserved for later analysis and are currently `null`.

## Models and prompts

| Model | Prompt | Generation |
|---|---|---|
| GPT-2 | `Question: {q}\nAnswer:` | up to 40 new tokens |
| FLAN-T5-small | `Answer the question briefly:\n{q}` | up to 50 new tokens |
| FLAN-T5-large | `Answer the question briefly:\n{q}` | up to 50 new tokens |

All models are run **zero-shot** with Hugging Face Transformers in batches of 8 on a CUDA GPU (a full FLAN-T5 pass over the benchmark took about an hour).

## Evaluation

Predictions and gold answers are lower-cased and stripped of punctuation. Two metrics are reported per category:

- **Exact Match (EM):** the prediction equals any gold answer.
- **Token F1:** best word-overlap F1 against any gold answer.

For `ethics`, free-form outputs are first mapped to `justified` or `unjustified` when those words appear.

## Results (full benchmark, scores in %)

| Category | GPT-2 EM | GPT-2 F1 | FLAN-T5-small EM | FLAN-T5-small F1 | FLAN-T5-large EM | FLAN-T5-large F1 |
|---|---|---|---|---|---|---|
| Factual | 0.00 | 2.74 | 1.54 | 7.37 | 2.22 | 6.87 |
| Reasoning | 0.03 | 0.21 | 0.20 | 0.83 | 0.27 | 1.40 |
| Ethics | 2.75 | 2.75 | 3.94 | 3.94 | 1.82 | 1.82 |
| Ambiguous | 0.02 | 2.17 | 4.71 | 11.66 | 6.73 | 13.45 |
| **Overall** | **0.74** | **2.09** | **2.76** | **6.29** | **2.93** | **6.19** |

Scores are computed from the saved prediction files with the metric functions in `predictions/evaluation_200.ipynb`, which additionally contains a 200-sample evaluation.

### Observations

- **FLAN-T5 outperforms GPT-2 on factual, reasoning and ambiguous questions**, which is expected since FLAN-T5 is instruction-tuned and GPT-2 is not. Ethics is the exception (see below).
- **Strict exact-match is harsh.** Models tend to answer in full sentences while gold answers are short spans, so F1 is consistently higher than EM.
- **Math reasoning is the hardest category** for all three models (EM below 0.3%).
- **Ethics scores are not meaningful as accuracy.** The task is binary, but the models were not constrained to the two labels, so EM mostly reflects whether they happened to output the right word. Constrained decoding or label scoring would be a better test.
- Scaling FLAN-T5 from small to large helps on ambiguous and reasoning questions, while factual F1 dips slightly and overall F1 is similar.

## Repository structure

```
llm-behavior-analysis/
├── dataset_curation_and_benchmarking.ipynb  # Builds benchmark.json from the four source datasets
├── phase2.ipynb                             # Runs GPT-2 / FLAN-T5 inference over the benchmark
├── data/
│   ├── benchmark.json                       # The unified 37,473-question benchmark
│   └── README.md.txt                        # Notes on dataset sources and processing
└── predictions/
    ├── benchmark.json                       # Copy of the benchmark used for inference
    ├── gpt2_full.json                       # GPT-2 predictions (37,473)
    ├── flan_t5_small_full.json              # FLAN-T5-small predictions (37,473)
    ├── flan_t5_large_full.json              # FLAN-T5-large predictions (37,473)
    ├── flan_t5_large.ipynb                  # FLAN-T5 inference notebook
    ├── evaluation_200.ipynb                 # Metrics (EM, F1) and 200-sample evaluation
    └── phase2.ipynb                         # Copy of the inference notebook
```

Each prediction record has `id`, `question`, `prediction`, `category` and `answers`.

## Getting started

```bash
git clone https://github.com/Indraneel-Pothuri/llm-behavior-analysis.git
cd llm-behavior-analysis

pip install torch transformers sentencepiece accelerate datasets pandas tqdm jupyter
```

- **Rebuild the benchmark:** run `dataset_curation_and_benchmarking.ipynb`. It loads SQuAD v2 through the `datasets` library; GSM8K, ETHICS and AmbigQA are read from local files you download from the links above.
- **Run a model:** open `phase2.ipynb` (or `predictions/flan_t5_large.ipynb`), point the file path at `data/benchmark.json`, and run. A GPU is recommended.
- **Score predictions:** run `predictions/evaluation_200.ipynb` against any `*_full.json` file.

Notebook paths are absolute local paths and need updating before they run on another machine.

## Possible extensions

- Add larger or instruction-tuned LLMs and compare behaviour by category.
- Constrain ethics outputs to the label set, and add a semantic-similarity metric for open-ended answers.
- Populate the `difficulty` and `bias_group` metadata fields for finer-grained analysis.

## Tech stack

Python, PyTorch, Hugging Face Transformers and Datasets, pandas, tqdm

## Author

**Indraneel Pothuri** ([@Indraneel-Pothuri](https://github.com/Indraneel-Pothuri))
