import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

HR_REPOs = [
    "TonnyWu/SentimentAnalysis_roberta_dairai_pretrained_best",
    "TonnyWu/SentimentAnalysis_roberta_dairai_best",
    "TonnyWu/SentimentAnalysis_bert_dairai_pretrained_best",
    "TonnyWu/SentimentAnalysis_bert_dairai_best",
]

HF_MODELS_DIR = Path("./HF_Models")
MODELS_DIR = Path("./Models")
HF_TOKEN = os.getenv("HF_TOKEN")
LOADED_MODELS = {}

def repo_local_dir(repo_id: str) -> tuple[Path, Path]:
    """Return the local Models path and fallback HF_Models path for a given repo."""
    repo_name = repo_id.split("/")[-1]
    return MODELS_DIR / repo_name, HF_MODELS_DIR / repo_name

def download_model(repo_id: str) -> Path:
    """Download the Hugging Face repo into ./HF_Models and return the local path."""
    _, hf_local_dir = repo_local_dir(repo_id)
    hf_local_dir.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(hf_local_dir),
        token=HF_TOKEN,
        max_workers=1,
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "pytorch_model.bin",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
            "vocab.txt",
        ],
    )
    return hf_local_dir


def load_model(repo_id: str):
    """Load from ./Models first, otherwise download to ./HF_Models and load from there."""
    if repo_id in LOADED_MODELS:
        return LOADED_MODELS[repo_id]

    models_path, hf_models_path = repo_local_dir(repo_id)

    if models_path.exists() and any(models_path.iterdir()):
        local_path = models_path
        print(f"Found local model directory in Models: {local_path}")
    else:
        if hf_models_path.exists() and any(hf_models_path.iterdir()):
            local_path = hf_models_path
            print(f"Found local model directory in HF_Models: {local_path}")
        else:
            print(f"Local model not found. Downloading from Hugging Face: {repo_id}")
            local_path = download_model(repo_id)

    tokenizer = AutoTokenizer.from_pretrained(
        str(local_path),
        local_files_only=True,
        use_fast=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(local_path),
        local_files_only=True,
    )

    LOADED_MODELS[repo_id] = (tokenizer, model)
    return tokenizer, model


def predict_sentence(sentence: str, repo_id: str):
    """Load a model and run single-sentence prediction."""
    tokenizer, model = load_model(repo_id)
    model.eval()

    inputs = tokenizer(
        sentence,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        pred_id = torch.argmax(logits, dim=1).item()

    return pred_id, logits.squeeze(0).tolist()


def get_label_map(repo_id: str):
    """Return a label mapping based on the model repository name."""
    repo_lower = repo_id.lower()
    if "dairai" in repo_lower:
        return {
            0: "sadness",
            1: "joy",
            2: "love",
            3: "anger",
            4: "fear",
            5: "surprise",
        }
    return {
        0: "negative",
        1: "positive",
    }


def predict_label(sentence: str, repo_id: str) -> str:
    """Predict the label name for a single sentence."""
    pred_id, _ = predict_sentence(sentence, repo_id)
    label_map = get_label_map(repo_id)
    return label_map.get(pred_id, str(pred_id))


def predict_file(input_path: str) -> Path:
    """Predict labels for each line in a file and write all model outputs in a readable format."""
    input_file = Path(input_path)
    output_file = input_file.with_name(f"{input_file.stem}_predictions.txt")

    # preload all models once
    for repo_id in HR_REPOs:
        load_model(repo_id)

    with input_file.open("r", encoding="utf-8") as fin, output_file.open("w", encoding="utf-8") as fout:
        for line in fin:
            sentence = line.strip()
            if not sentence:
                continue

            print(f"\nPredicting: {sentence}")
            fout.write(f"{sentence}\n")
            for repo_id in HR_REPOs:
                label = predict_label(sentence, repo_id)
                model_name = repo_id.split("/")[-1]
                print(f"{model_name}: {label}")
                fout.write(f"{model_name}: {label}\n")
            fout.write("\n")

    return output_file


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <sentence_or_file_path>")
        sys.exit(1)

    user_input = sys.argv[1]

    try:
        input_path = Path(user_input)

        if input_path.exists() and input_path.is_file():
            output_file = predict_file(str(input_path))
            print(f"\nPredictions written to: {output_file}")
        else:
            for repo_id in HR_REPOs:
                model_name = repo_id.split("/")[-1]
                label = predict_label(user_input, repo_id)
                print(f"{model_name}: {label}")
    except Exception as e:
        print("Failed to run prediction.")
        print(type(e).__name__, e)
