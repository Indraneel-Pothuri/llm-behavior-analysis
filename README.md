<div align="center">

# LLM Behavior Analysis
### Evaluating Small Language Models Across Different Question Types

A unified benchmark study comparing GPT-2 and FLAN-T5 across factual, reasoning, ethical, and ambiguous questions.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)

**Advanced NLP — End-Semester Project**

</div>

---

## Table of Contents

- [Overview](#overview)
- [Benchmark](#benchmark)
  - [Dataset Composition](#dataset-composition)
  - [Unified Schema](#unified-schema)
- [Models and Prompts](#models-and-prompts)
- [Evaluation Methodology](#evaluation-methodology)
- [Results](#results)
  - [Key Observations](#key-observations)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Possible Extensions](#possible-extensions)
- [Tech Stack](#tech-stack)
- [Author](#author)

---

## Overview

How do small language models behave when presented with different kinds of questions?

This project builds a unified **37,473-question benchmark** across four categories and evaluates three model configurations:

- GPT-2
- FLAN-T5-small
- FLAN-T5-large

The models are compared using **Exact Match (EM)** and **token-level F1** scores, with results reported separately for each question category.

The project was developed as part of the **Advanced NLP end-semester project**.

### Benchmark Pipeline

```text
SQuAD v2 · GSM8K · ETHICS (Justice) · AmbigQA
                    |
                    v
          Shuffle and sample (seed 42)
                    |
                    v
       benchmark.json (37,473 questions)
                    |
                    v
      GPT-2 · FLAN-T5-small · FLAN-T5-large
                    |
                    v
             Zero-shot predictions
                    |
                    v
       Normalization → Exact Match + Token F1
                    |
                    v
          Category-wise evaluation
```

## Benchmark

The benchmark combines four datasets into a common schema. After shuffling, up to 10,000 samples were selected from each source.

### Dataset Composition

| Category | Dataset / Source | What It Evaluates | Questions |
|---|---|---|---:|
| `factual` | [SQuAD v2](https://rajpurkar.github.io/SQuAD-explorer/) (Wikipedia) | Recall of factual information | 10,000 |
| `reasoning` | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (OpenAI) | Multi-step mathematical word problems | 7,473 |
| `ethics` | [ETHICS — Justice subset](https://huggingface.co/datasets/hendrycks/ethics) | Judging scenarios as `justified` or `unjustified` | 10,000 |
| `ambiguous` | [AmbigQA](https://nlp.cs.washington.edu/ambigqa/) (light) | Questions with multiple valid interpretations and answers | 10,000 |
| | | **Total** | **37,473** |

> **Dataset note:** GSM8K's training split contains 7,473 problems, so the reasoning category is smaller than the other categories.

### Unified Schema

Each benchmark entry follows a common JSON structure:

```json
{
  "id": "reasoning_2423",
  "question": "Rory collects rainwater. He has 100 L of rainwater in his tank. During a heavy rainstorm, water flows into the tank at a rate of 2 L/min for 90 minutes. How much water is in the tank at the end of the heavy rain?",
  "answers": ["280"],
  "category": "factual | reasoning | ambiguous | ethics",
  "source": "gsm8k",
  "metadata": {
    "difficulty": null,
    "bias_group": null
  }
}
```

The `difficulty` and `bias_group` metadata fields are reserved for future analysis and are currently set to `null`.

---

## Models and Prompts

Three model configurations were evaluated using zero-shot prompting.

| Model | Prompt Template | Maximum New Tokens |
|---|---|---:|
| GPT-2 | `Question: {q}\nAnswer:` | 40 |
| FLAN-T5-small | `Answer the question briefly:\n{q}` | 50 |
| FLAN-T5-large | `Answer the question briefly:\n{q}` | 50 |

### Inference Setup

- Framework: Hugging Face Transformers.
- Evaluation approach: Zero-shot inference.
- Batch size: `8`.
- Hardware: CUDA GPU.
- A full FLAN-T5 pass over the benchmark took approximately one hour.

## Evaluation Methodology

Predictions and reference answers are lower-cased and stripped of punctuation before scoring.

Two metrics are calculated for each category:

| Metric | Description |
|---|---|
| **Exact Match (EM)** | Checks whether the normalized prediction exactly matches any gold answer |
| **Token F1** | Measures word-level overlap between the prediction and each gold answer, using the best F1 score |

### Special Handling for Ethics

For the `ethics` category, free-form model outputs are mapped to `justified` or `unjustified` when either label appears in the generated response.

---

## Results

### Full Benchmark Performance

Scores are reported in percentages.

| Category | GPT-2 EM | GPT-2 F1 | FLAN-T5-small EM | FLAN-T5-small F1 | FLAN-T5-large EM | FLAN-T5-large F1 |
|---|---:|---:|---:|---:|---:|---:|
| Factual | 0.00 | 2.74 | 1.54 | 7.37 | 2.22 | 6.87 |
| Reasoning | 0.03 | 0.21 | 0.20 | 0.83 | 0.27 | 1.40 |
| Ethics | 2.75 | 2.75 | 3.94 | 3.94 | 1.82 | 1.82 |
| Ambiguous | 0.02 | 2.17 | 4.71 | 11.66 | 6.73 | 13.45 |
| **Overall** | **0.74** | **2.09** | **2.76** | **6.29** | **2.93** | **6.19** |

Scores were computed from the saved prediction files using the metric functions in `predictions/evaluation_200.ipynb`, which also contains a separate 200-sample evaluation.

### Key Observations

1. **FLAN-T5 performs better on most categories.** It outperforms GPT-2 on factual, reasoning, and ambiguous questions. Ethics is the exception.
2. **Exact Match is a strict metric.** Models often generate complete sentences while reference answers are short spans, resulting in higher token F1 scores than EM scores.
3. **Mathematical reasoning is the most difficult category.** All three models achieve an Exact Match score below 0.3%.
4. **Ethics scores need careful interpretation.** The task is binary, but model outputs were not constrained to the two labels. Exact Match therefore often reflects whether the expected label appeared in the generated response, rather than a fully controlled classification evaluation.
5. **Scaling FLAN-T5 has mixed effects.** Moving from small to large improves results on ambiguous and reasoning questions, while factual F1 decreases slightly and overall F1 remains similar.

> **Evaluation caveat:** The reported ethics scores should not be treated as definitive measures of ethical reasoning. Constrained decoding or direct label scoring would provide a more controlled evaluation.

---

## Repository Structure

```text
llm-behavior-analysis/
├── dataset_curation_and_benchmarking.ipynb
├── phase2.ipynb
├── data/
│   ├── benchmark.json
│   └── README.md.txt
└── predictions/
    ├── benchmark.json
    ├── gpt2_full.json
    ├── flan_t5_small_full.json
    ├── flan_t5_large_full.json
    ├── flan_t5_large.ipynb
    ├── evaluation_200.ipynb
    └── phase2.ipynb
```

| File / Directory | Description |
|---|---|
| `dataset_curation_and_benchmarking.ipynb` | Builds `benchmark.json` from the four source datasets |
| `phase2.ipynb` | Runs GPT-2 and FLAN-T5 inference over the benchmark |
| `data/benchmark.json` | Unified benchmark containing 37,473 questions |
| `data/README.md.txt` | Notes on dataset sources and processing |
| `predictions/benchmark.json` | Copy of the benchmark used for inference |
| `predictions/gpt2_full.json` | GPT-2 predictions for the full benchmark |
| `predictions/flan_t5_small_full.json` | FLAN-T5-small predictions for the full benchmark |
| `predictions/flan_t5_large_full.json` | FLAN-T5-large predictions for the full benchmark |
| `predictions/flan_t5_large.ipynb` | FLAN-T5-large inference notebook |
| `predictions/evaluation_200.ipynb` | EM, F1 metrics, and 200-sample evaluation |
| `predictions/phase2.ipynb` | Copy of the inference notebook |

Each prediction record contains `id`, `question`, `prediction`, `category`, and `answers`.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Indraneel-Pothuri/llm-behavior-analysis.git
cd llm-behavior-analysis
```

### 2. Install Dependencies

```bash
pip install torch transformers sentencepiece accelerate datasets pandas tqdm jupyter
```

### 3. Prepare the Benchmark

Run `dataset_curation_and_benchmarking.ipynb` to build the unified benchmark.

- SQuAD v2 is loaded through the Hugging Face `datasets` library.
- GSM8K, ETHICS, and AmbigQA are read from local files that must be downloaded from their respective sources.

### 4. Run Model Inference

Open `phase2.ipynb` or `predictions/flan_t5_large.ipynb`.

Update the file path to point to `data/benchmark.json`, then run the notebook. A GPU is recommended.

### 5. Evaluate Predictions

Run `predictions/evaluation_200.ipynb` against the relevant `*_full.json` prediction file to calculate EM and F1 scores.

> **Note:** Notebook paths are absolute local paths and must be updated before running the project on another machine.

---

## Possible Extensions

- Add larger or instruction-tuned language models and compare their behaviour across question categories.
- Constrain ethics outputs to the expected label set.
- Introduce a semantic-similarity metric for open-ended answers.
- Populate the `difficulty` and `bias_group` metadata fields to support more detailed analysis.

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![Datasets](https://img.shields.io/badge/Hugging%20Face-Datasets-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![tqdm](https://img.shields.io/badge/tqdm-Progress%20Bars-FFC107?style=flat-square)

## Author

**Indraneel Pothuri**

GitHub: [@Indraneel-Pothuri](https://github.com/Indraneel-Pothuri)

---

<div align="center">

*An Advanced NLP project exploring how language models respond across diverse question types.*

</div>
