# SST-2 Sentiment Classifier — Usage Guide

## Requirements

- Python 3.10+
- The `Models/` folder with trained weights (received from teammate)

## Setup

**1. Clone the repo and go to the project folder:**
```bash
git clone https://gitlab.cse.unsw.edu.au/z5637209/comp6713.git
cd comp6713
git checkout card-6
```

**2. Install dependencies:**
```bash
pip install transformers datasets peft accelerate vaderSentiment scikit-learn pandas numpy --break-system-packages
```

**3. Place the `Models/` folder (received from teammate) inside the project folder.**

Your folder structure should look like this:
```
comp6713/
├── predict.py
├── Models/
│   ├── bert_sst2_best/          ← fine-tuned BERT weights
│   ├── roberta_sst2_best/       ← fine-tuned RoBERTa weights
│   ├── bert_lora_sst2_best/     ← BERT + LoRA weights
│   └── roberta_lora_sst2_best/  ← RoBERTa + LoRA weights
└── ...
```

---

## Command Line Usage

### Single sentence input (`--text`)

```bash
python3 predict.py --text "This movie was amazing!" --model roberta
```

Output:
```
Loading model: roberta ...
Model loaded.

Sentiment : Positive
Confidence: 98.72%
```

### File input (`--file`)

Create a text file with one sentence per line, e.g. `inputs.txt`:
```
This movie was amazing!
The plot was boring and predictable.
A masterpiece of modern cinema.
```

Then run:
```bash
python3 predict.py --file inputs.txt --model roberta
```

Output:
```
#     Sentiment    Confidence   Sentence
----------------------------------------------------------------------
1     Positive     98.72%       This movie was amazing!
2     Negative     87.43%       The plot was boring and predictable.
3     Positive     95.10%       A masterpiece of modern cinema.
```

---

## Available Models

| Model | Description | Weights needed |
|---|---|---|
| `bert-pretrained` | BERT base, no SST-2 training (~50% acc) | No (auto download) |
| `roberta-pretrained` | RoBERTa base, no SST-2 training (~50% acc) | No (auto download) |
| `bert` | Fine-tuned BERT | `Models/bert_sst2_best/` |
| `roberta` | Fine-tuned RoBERTa **(default)** | `Models/roberta_sst2_best/` |
| `bert-lora` | BERT + LoRA | `Models/bert_lora_sst2_best/` |
| `roberta-lora` | RoBERTa + LoRA | `Models/roberta_lora_sst2_best/` |

**Example with different models:**
```bash
python3 predict.py --text "Great film!" --model bert
python3 predict.py --text "Great film!" --model bert-lora
python3 predict.py --text "Great film!" --model roberta-lora
python3 predict.py --text "Great film!" --model bert-pretrained
```
