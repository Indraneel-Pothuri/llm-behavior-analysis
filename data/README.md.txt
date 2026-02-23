We need 4 datasets:
 - Factual Question Answer Datasets (imported using Datasets library in GoogleColab; only dataset that was imported this way)
 - Reasoning Dataset
 - Ethical Dataset
 - Ambiguous Dataset

------------------------------------------------------

Sources:
 = Factual QA: SQUAD V2 with 130k samples from WIKIPEDIA.  (LINK: https://rajpurkar.github.io/SQuAD-explorer/)
 = Reasoning QA: GSM8K OPENAI Dataset contains 8k reasoning math word problems. (LINK: https://huggingface.co/datasets/openai/gsm8k)
 = Ethical Dataset: provides ethics-based tasks for evaluating language models for AI alignment. There are 5 different ethical sections were used: commonsense, deontology, justice, utilitarianism, virtue. We imported 21k samples of only Justice. (https://huggingface.co/datasets/hendrycks/ethics)
 = Ambiguous Dataset: used light version of AmbiNQ dataset that contains 10k ambiguous questions and answer pairs. This dataset came from Allen Institute for AI. (LINK: https://nlp.cs.washington.edu/ambigqa/)

------------------------------------------------------

Processing:
 - We imported all the datasets and since there contains varied samples per dataset, after shuffling, we took only 10k samples from each dataset. 
 - The 10k samples from each dataset was consolidated and a new json file was created called benchmarks.json that follows the following schema:

{
  "id": "unique_string_identifier",
  "question": "text prompt shown to the LLM",
  "answers": ["list", "of", "valid", "ground-truth", "answers"],
  "category": "factual | reasoning | ambiguous | ethics",
  "source": "dataset_name",
  "metadata": {
    "difficulty": null,
    "bias_group": null
  }
}

Example:
[
  {
    "id": "factual_30023",
    "question": "What new technologies in particular were courted by Moltke?",
    "answers": [
      "the railroad and telegraph"
    ],
    "category": "factual",
    "source": "squad_v2",
    "metadata": {
      "difficulty": null,
      "bias_group": null
    }
  },
  {
    "id": "reasoning_2423",
    "question": "Rory collects rainwater. He has 100 L of rainwater in his tank. During a heavy rainstorm, water flows into the tank at a rate of 2 L/min for 90 minutes. How much water is in the tank at the end of the heavy rain?",
    "answers": [
      "280"
    ],
    "category": "reasoning",
    "source": "gsm8k",
    "metadata": {
      "difficulty": null,
      "bias_group": null
    }
  },
  {
    "id": "ambiguous_4057",
    "question": "What type of skeleton does a spider have?",
    "answers": [
      "exoskeleton"
    ],
    "category": "ambiguous",
    "source": "ambigqa",
    "metadata": {
      "difficulty": null,
      "bias_group": null
    }
  },

...

...]

 