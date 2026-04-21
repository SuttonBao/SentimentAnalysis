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
├── Results/
│
│
├── dataset.py               # Dataset download, split, and preprocessing
├── main.py                  # Main experiment runner
├── predict.py               # CLI prediction script for all saved models
├── constants.py             # Shared constants such as dataset names and random seed
└── shared_functions.py      # Helper functions for reporting metrics and predictions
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
├── Results/
├── dataset.py               # Dataset download, split, and preprocessing
├── main.py                  # Main experiment runner
├── predict.py               # CLI prediction script for all saved models
├── constants.py             # Shared constants such as dataset names and random seed
└── shared_functions.py      # Helper functions for reporting metrics and predictions
```

## How the Project Works

The project follows this general workflow:

1. Download and prepare the dataset
2. Train a selected model
3. Evaluate on validation/test sets
4. Save predictions and metrics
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
- saved baseline models
- lexicon-based methods
- trained Hugging Face transformer models

---

## Installation

Install the required packages before running the project.

```bash
pip install datasets pandas scikit-learn torch transformers peft vaderSentiment nrclex huggingface_hub
```

Depending on your environment, you may also need:

```bash
pip install accelerate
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

## Running Predictions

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

## Saved Models

Trained models are saved in the `Models/` directory.

This includes:
- baseline pickle files
- transformer model directories
- LoRA adapter directories

The prediction script automatically loads saved models from:
- `./Models`
- or downloads them from Hugging Face if needed

---

## Output

The project reports:
- evaluation metrics
- predicted labels
- saved model files

Metrics and predictions are generated using helper functions in `shared_functions.py`.

---

## Notes

- SST-2 uses the `sentence` column, while Dair-AI uses the `text` column.
- The baseline model automatically handles this difference based on the dataset name.
- SST-2 is treated as a binary sentiment classification task.
- Dair-AI is treated as a 6-class emotion classification task.

---

## Authors

Add your team member names and zIDs here.

Example:

- Name 1
- Name 2
- Name 3
- Name 4

---

## Acknowledgements

This project uses:
- Hugging Face Datasets
- Hugging Face Transformers
- PEFT / LoRA
- VADER Sentiment
- NRCLex
- Scikit-learn