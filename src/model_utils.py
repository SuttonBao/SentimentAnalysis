from pathlib import Path
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Hugging Face upload model
HF_MODEL_REPOS = {
    "bert_frozen": "TonnyWu/comp6713_bert_frozen_best",
    "bert_finetuned": "TonnyWu/comp6713_bert_finetuned_best",
    "roberta_frozen": "TonnyWu/comp6713_roberta_frozen_best",
    "roberta_finetuned": "TonnyWu/comp6713_roberta_finetuned_best",
}

# Local paths use first if available
# Else use models in uploading Hugging Face
def load_model_and_tokenizer(model_key, local_path=None):
    if local_path is not None:
        local_path = Path(local_path)
        if local_path.exists():
            print(f"Loading local model from: {local_path}")
            tokenizer = AutoTokenizer.from_pretrained(local_path)
            model = AutoModelForSequenceClassification.from_pretrained(local_path)
            model.eval()
            return tokenizer, model

    hf_repo = HF_MODEL_REPOS[model_key]
    print(f"Loading model from Hugging Face: {hf_repo}")
    tokenizer = AutoTokenizer.from_pretrained(hf_repo)
    model = AutoModelForSequenceClassification.from_pretrained(hf_repo)
    model.eval()
    return tokenizer, model

# ======================
# PREDICT FUNCTION
# ======================
def predict(model, tokenizer, texts):
    preds = []

    for text in texts:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        with torch.no_grad():
            outputs = model(**inputs)
            pred = torch.argmax(outputs.logits, dim=1).item()

        preds.append(pred)

    return np.array(preds)