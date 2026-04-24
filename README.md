# COMP6713 NLP Project

## Information

#### Team name
HD_Group

#### Project title
Sentiment Analysis

#### Team members
- z5512130 Sutton Zheng
- z5517433 Tonny Wu
- z5620437 Chi-Hsien Lin
- z5637209 Duong Gia Tuan Au

---

## Project Overview

This project compares multiple NLP approaches on two text classification tasks:

- **SST-2**: binary sentiment classification (`negative` / `positive`)
- **Dair-AI Emotion**: 6-class emotion classification (`sadness`, `joy`, `love`, `anger`, `fear`, `surprise`)

We implement and evaluate methods from three main categories:

1. **Lexicon-based (rule-based) methods**
   - VADER
   - NRC Lexicon

2. **Classical machine learning (statistical) baseline**
   - TF-IDF + Logistic Regression

3. **Transformer-based models**
   - BERT and RoBERTa fine-tuned models for SST-2
   - LoRA-based fine-tuning models for SST-2
   - Pretrained/frozen backbone vs fully fine-tuned models for Dair-AI

The goal of this project is to compare rule-based, statistical, and transformer approaches across different NLP classification tasks and datasets.

---

## Datasets

### 1. [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2)
- Task: Sentiment classification
- Labels:
  - `0` = negative
  - `1` = positive
- Text column: `sentence`

### 2. [Dair-AI Emotion](https://huggingface.co/datasets/dair-ai/emotion)
- Task: Emotion classification
- Labels:
  - `0` = sadness
  - `1` = joy
  - `2` = love
  - `3` = anger
  - `4` = fear
  - `5` = surprise
- Text column: `text`

---

## Methods Implemented

### 1. Lexicon-based Methods

#### [VADER](https://github.com/cjhutto/vaderSentiment)
Used for SST-2 sentiment classification.  
VADER computes sentiment polarity scores for each sentence and predicts:
- positive if compound score > 0
- negative otherwise

#### [NRC](https://github.com/DemetersSon83/NRCLex)
Used for Dair-AI emotion classification.  
NRCLex is used to extract emotion-related scores from text, and a rule-based mapping is applied to predict one of the six emotion labels.

---

### 2. Baseline Model

The baseline model uses:

- **TF-IDF** for feature extraction
- **Logistic Regression** for classification

This baseline is implemented for both:
- SST-2
- Dair-AI

---

### 3. Transformer Models

#### SST-2
- BERT fine-tuned
- RoBERTa fine-tuned
- BERT + LoRA
- RoBERTa + LoRA

#### Dair-AI
- BERT pretrained (frozen backbone)
- RoBERTa pretrained (frozen backbone)
- BERT fine-tuned
- RoBERTa fine-tuned

---

## Project Structure

```text
comp6713/
│
├── Baseline/
│   ├── baseline.py          # TF-IDF + Logistic Regression baseline
│   └── vectorizer.py        # TF-IDF vectorizer wrapper
│
├── Lexicon/
│   ├── VADER.py             # VADER rule-based sentiment classifier
│   └── NRC.py               # NRC lexicon-based emotion classifier
│
├── Models/                  # Save the models after training
│   ├── bert_model.py        # SST-2 BERT / SST-2 BERT+LoRA / Dair-AI BERT models
│   └── roberta_model.py     # SST-2 RoBERTa / SST-2 RoBERTa+LoRA / Dair-AI RoBERTa models
│
├── Results/                 # Save the metrics and predictions csv files
│
├── dataset.py               # Dataset download, split, and preprocessing
├── main.py                  # Main experiment runner
├── predict.py               # CLI prediction script for all saved models
├── constants.py             # Shared constants such as dataset names and random seed
└── shared_functions.py      # Helper functions for reporting metrics and predictions
```

## How the Project Works

The project follows this general workflow: run `main.py`

1. Download and prepare the datasets
2. Train selected models and save to `Models/`
3. Evaluate on validation/test sets
4. Save predictions and metrics to `Results/`
5. Load trained models for inference using `predict.py`

---

## Main Components

### `dataset.py`
Responsible for:
- downloading datasets from Hugging Face
- preparing train / validation / test splits
- returning text and labels using a unified interface

### `Baseline/baseline.py`
Implements the classical ML baseline:
- TF-IDF feature extraction
- Logistic Regression classifier

### `Lexicon/VADER.py`
Implements a rule-based sentiment classifier for SST-2 using VADER.

### `Lexicon/NRC.py`
Implements a lexicon-based emotion classifier for Dair-AI using NRCLex.

### `Models/bert_model.py`
Contains:
- fine-tuned BERT for SST-2
- BERT + LoRA for SST-2
- pretrained/frozen BERT for Dair-AI
- fully fine-tuned BERT for Dair-AI

### `Models/roberta_model.py`
Contains:
- fine-tuned RoBERTa for SST-2
- RoBERTa + LoRA for SST-2
- pretrained/frozen RoBERTa for Dair-AI
- fully fine-tuned RoBERTa for Dair-AI

### `predict.py`
Provides a command-line interface for running predictions using:
- saved baseline models (.pkl)
- lexicon-based methods
- either saved transformer models
- or trained Hugging Face transformer models

---

## Installation

Install the required packages before running the project.

```bash
pip install -r requirements.txt
```

---

## Running Experiments

### Run the main script

```bash
python main.py
```

Inside `main.py`, you can choose which experiments to run by commenting/uncommenting the corresponding function calls:

- `baseline(dair_ai_dataset, sst2_dataset)`
- `lexicon_analysis(dair_ai_dataset, sst2_dataset)`
- `sst2_models(sst2_dataset)`
- `dair_ai_pretrained_models(dair_ai_dataset)`
- `dair_ai_models(dair_ai_dataset)`

---

## Saved Models

Trained models are saved in the `Models/` directory.

This includes:
- baseline pickle files
- transformer model directories
- LoRA adapter directories

---

## Output

The project reports:
- evaluation metrics    `Results/*_metrics.csv`
- predicted labels      `Results/*_predictions.csv`
- saved model files     `Models/*_best`

Metrics and predictions are generated using helper functions in `shared_functions.py`.

---

## Notes

- SST-2 uses the `sentence` column, while Dair-AI uses the `text` column.
- The baseline model automatically handles this difference based on the dataset name.
- SST-2 is treated as a binary sentiment classification task.
- Dair-AI is treated as a 6-class emotion classification task.

---

## Running Command line testing

Models are required. The prediction script `predict.py` automatically loads saved models from:
- `./Models`
- or downloads them from Hugging Face if any model missing in `./Models`

Or you can manually download them (transformer-based models) from [here](https://huggingface.co/TonnyWu).
**Notice** Baseline models (`sst_baseline.pkl` and `dair-ai_baseline.pkl`) must be train by `main.py` in advance.

### Predict a single sentence

```bash
python predict.py --text "I really enjoyed this movie."
```

### Predict from a file

```bash
python predict.py --file input.txt
```

This will generate predictions from all supported models and write the output to a file.

---

## Acknowledgements

This project uses:
- Hugging Face Datasets
- Hugging Face Transformers
- PEFT / LoRA
- VADER Sentiment
- NRCLex
- Scikit-learn