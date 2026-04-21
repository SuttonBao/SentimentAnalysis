# COMP6713 NLP Project

## Project Overview

This project compares multiple NLP approaches on two text classification tasks:

- **SST-2**: binary sentiment classification (`negative` / `positive`)
- **Dair-AI Emotion**: 6-class emotion classification (`sadness`, `joy`, `love`, `anger`, `fear`, `surprise`)

We implement and evaluate methods from three main categories:

1. **Lexicon-based methods**
   - VADER
   - NRC Lexicon

2. **Classical machine learning baseline**
   - TF-IDF + Logistic Regression

3. **Transformer-based models**
   - BERT
   - RoBERTa
   - LoRA-based fine-tuning
   - Pretrained/frozen backbone vs fully fine-tuned models for Dair-AI

The goal of this project is to compare rule-based, statistical, and neural approaches across different NLP classification tasks and datasets.

---

## Datasets

### 1. SST-2
- Task: Sentiment classification
- Labels:
  - `0` = negative
  - `1` = positive
- Text column: `sentence`

### 2. Dair-AI Emotion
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

#### VADER
Used for SST-2 sentiment classification.  
VADER computes sentiment polarity scores for each sentence and predicts:
- positive if compound score > 0
- negative otherwise

#### NRC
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
├── Models/
│   ├── bert_model.py        # BERT / BERT+LoRA / Dair-AI BERT models
│   └── roberta_model.py     # RoBERTa / RoBERTa+LoRA / Dair-AI RoBERTa models
│
├── dataset.py               # Dataset download, split, and preprocessing
├── main.py                  # Main experiment runner
├── predict.py               # CLI prediction script for all saved models
├── constants.py             # Shared constants such as dataset names and random seed
└── shared_functions.py      # Helper functions for reporting metrics and predictions