import os
import sys
from pathlib import Path
import pickle
from Baseline.vectorizer import Vectorizer
from Lexicon.VADER import VADER
from Lexicon.NRC import NRC

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import AutoPeftModelForSequenceClassification

baseline_model_names = [
    "sst2_baseline",
    "dair-ai_baseline",
]

lexicon_model_names = [
    "vader",
    "nrc",
]

DISPLAY_NAME_MAP = {
    "sst2_baseline": "SST-2_Baseline",
    "dair-ai_baseline": "Dair-AI_Baseline",
    "vader": "SST-2_VADER_Lexicon",
    "nrc": "Dair-AI_NRC_Lexicon",
    "TonnyWu/bert_sst2_best": "SST-2_BERT_Fine-tuned_Best",
    "TonnyWu/bert_lora_sst2_best": "SST-2_BERT_LoRA_Best",
    "TonnyWu/roberta_sst2_best": "SST-2_RoBERTa_Fine-tuned_Best",
    "TonnyWu/roberta_lora_sst2_best": "SST-2_RoBERTa_LoRA_Best",
    "TonnyWu/bert_dairai_pretrained_best": "Dair-AI_BERT_Pre-trained_Best",
    "TonnyWu/bert_dairai_best": "Dair-AI_BERT_Fine-tuned_Best",
    "TonnyWu/roberta_dairai_pretrained_best": "Dair-AI_RoBERTa_Pre-trained_Best",
    "TonnyWu/roberta_dairai_best": "Dair-AI_RoBERTa_Fine-tuned_Best",
}

DISPLAY_NAME_WIDTH = 34

def get_display_name(name: str) -> str:
    """Return a user-friendly display name for a model."""
    return DISPLAY_NAME_MAP.get(name, name)

HR_REPOs = [
    "TonnyWu/bert_base_sst2",
    "TonnyWu/bert_sst2_best",
    "TonnyWu/bert_lora_sst2_best",
    "TonnyWu/roberta_base_sst2",
    "TonnyWu/roberta_sst2_best",
    "TonnyWu/roberta_lora_sst2_best",
    "TonnyWu/bert_dairai_pretrained_best",
    "TonnyWu/bert_dairai_best",
    "TonnyWu/roberta_dairai_pretrained_best",
    "TonnyWu/roberta_dairai_best",
]

HF_MODELS_DIR = Path("./HF_Models")
MODELS_DIR = Path("./Models")
HF_TOKEN = os.getenv("HF_TOKEN")
LOADED_MODELS = {}
LOADED_BASELINES = {}
LOADED_LEXICONS = {}

def repo_local_dir(repo_id: str) -> tuple[Path, Path]:
    """Return the local Models path and fallback HF_Models path for a given repo."""
    repo_name = repo_id.split("/")[-1]
    return MODELS_DIR / repo_name, HF_MODELS_DIR / repo_name

def baseline_model_path(model_name: str) -> Path:
    """Return the local pickle path for a trained baseline model."""
    return MODELS_DIR / f"{model_name}.pkl"

def load_baseline_model(model_name: str):
    """Load a trained baseline model and vectorizer from ./Models."""
    if model_name in LOADED_BASELINES:
        return LOADED_BASELINES[model_name]

    model_path = baseline_model_path(model_name)
    if not model_path.exists():
        raise FileNotFoundError(f"Baseline model not found: {model_path}")

    with model_path.open("rb") as f:
        saved = pickle.load(f)

    baseline_model = saved["model"]
    vectorizer = saved["vectorizer"]
    LOADED_BASELINES[model_name] = (baseline_model, vectorizer)
    return baseline_model, vectorizer


def load_lexicon_model(model_name: str):
    """Load and cache a lexicon-based model."""
    if model_name in LOADED_LEXICONS:
        return LOADED_LEXICONS[model_name]

    if model_name == "vader":
        model = VADER()
    elif model_name == "nrc":
        model = NRC()
    else:
        raise ValueError(f"Unknown lexicon model: {model_name}")

    LOADED_LEXICONS[model_name] = model
    return model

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
            "adapter_model.safetensors",
            "adapter_config.json",
        ],
    )
    return hf_local_dir


def is_lora_model_dir(local_path: Path) -> bool:
    """Return True if the local directory looks like a PEFT/LoRA adapter model."""
    return (local_path / "adapter_config.json").exists() or (local_path / "adapter_model.safetensors").exists()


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

    if is_lora_model_dir(local_path):
        model = AutoPeftModelForSequenceClassification.from_pretrained(
            str(local_path),
            local_files_only=True,
        )
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            str(local_path),
            local_files_only=True,
        )

    LOADED_MODELS[repo_id] = (tokenizer, model)
    return tokenizer, model


def predict_sentence(sentence: str, model_name: str):
    """Load a transformer model and run single-sentence prediction."""
    tokenizer, model = load_model(model_name)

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


def predict_baseline_sentence(sentence: str, model_name: str):
    """Load a baseline model and run single-sentence prediction."""
    baseline_model, vectorizer = load_baseline_model(model_name)
    features = vectorizer.transform([sentence])
    pred_id = int(baseline_model.predict(features)[0])
    return pred_id


def predict_lexicon_sentence(sentence: str, model_name: str):
    """Run single-sentence prediction with a lexicon model."""
    model = load_lexicon_model(model_name)

    if model_name == "vader":
        return int(model.analyse_sentiment_of_a_sentence(sentence))
    elif model_name == "nrc":
        return int(model.analyse_emotion_of_a_sentence(sentence))
    else:
        raise ValueError(f"Unknown lexicon model: {model_name}")


def get_label_map(model_name: str):
    """Return a label mapping based on the model or repository name."""
    name_lower = model_name.lower()
    if name_lower == "nrc" or "dairai" in name_lower or "dair-ai" in name_lower:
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


def predict_label(sentence: str, model_name: str) -> str:
    """Predict the label name for a single sentence using either a baseline or HF model."""
    if model_name in baseline_model_names:
        pred_id = predict_baseline_sentence(sentence, model_name)
    elif model_name in lexicon_model_names:
        pred_id = predict_lexicon_sentence(sentence, model_name)
    else:
        pred_id, _ = predict_sentence(sentence, model_name)

    label_map = get_label_map(model_name)
    return label_map.get(pred_id, str(pred_id))


def predict_file(input_path: str) -> Path:
    """Predict labels for each line in a file and write all model outputs in a readable format."""
    input_file = Path(input_path)
    output_file = input_file.with_name(f"{input_file.stem}_predictions.txt")

    # preload all models once
    for model_name in baseline_model_names:
        load_baseline_model(model_name)
    for model_name in lexicon_model_names:
        load_lexicon_model(model_name)
    for repo_id in HR_REPOs:
        load_model(repo_id)

    with input_file.open("r", encoding="utf-8") as fin, output_file.open("w", encoding="utf-8") as fout:
        for line in fin:
            sentence = line.strip()
            if not sentence:
                continue

            print(f"\nPredicting: {sentence}")
            fout.write(f"{sentence}\n")

            sst2_items = [
                "sst2_baseline",
                "vader",
                "TonnyWu/bert_sst2_best",
                "TonnyWu/bert_lora_sst2_best",
                "TonnyWu/roberta_sst2_best",
                "TonnyWu/roberta_lora_sst2_best",
            ]

            dairai_items = [
                "dair-ai_baseline",
                "nrc",
                "TonnyWu/bert_dairai_pretrained_best",
                "TonnyWu/bert_dairai_best",
                "TonnyWu/roberta_dairai_pretrained_best",
                "TonnyWu/roberta_dairai_best",
            ]

            for model_name in sst2_items:
                label = predict_label(sentence, model_name)
                display_name = get_display_name(model_name)
                print(f"{display_name:<{DISPLAY_NAME_WIDTH}}: {label}")
                fout.write(f"{display_name:<{DISPLAY_NAME_WIDTH}}: {label}\n")

            print()
            fout.write("\n")

            for model_name in dairai_items:
                label = predict_label(sentence, model_name)
                display_name = get_display_name(model_name)
                print(f"{display_name:<{DISPLAY_NAME_WIDTH}}: {label}")
                fout.write(f"{display_name:<{DISPLAY_NAME_WIDTH}}: {label}\n")

    return output_file


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python predict.py --text <sentence> | python predict.py --file <input_file>")
        sys.exit(1)

    mode = sys.argv[1]
    user_input = sys.argv[2]

    try:
        if mode == "--file":
            input_path = Path(user_input)
            if input_path.exists() and input_path.is_file():
                output_file = predict_file(str(input_path))
                print(f"\nPredictions written to: {output_file}")
            else:
                print(f"File not found: {user_input}")
                sys.exit(1)

        elif mode == "--text":
            # preload all models first
            for model_name in baseline_model_names:
                load_baseline_model(model_name)

            for model_name in lexicon_model_names:
                load_lexicon_model(model_name)

            for repo_id in HR_REPOs:
                load_model(repo_id)

            print()

            sst2_items = [
                "sst2_baseline",
                "vader",
                "TonnyWu/bert_sst2_best",
                "TonnyWu/bert_lora_sst2_best",
                "TonnyWu/roberta_sst2_best",
                "TonnyWu/roberta_lora_sst2_best",
            ]

            dairai_items = [
                "dair-ai_baseline",
                "nrc",
                "TonnyWu/bert_dairai_pretrained_best",
                "TonnyWu/bert_dairai_best",
                "TonnyWu/roberta_dairai_pretrained_best",
                "TonnyWu/roberta_dairai_best",
            ]

            for model_name in sst2_items:
                label = predict_label(user_input, model_name)
                display_name = get_display_name(model_name)
                print(f"{display_name:<{DISPLAY_NAME_WIDTH}}: {label}")

            print()

            for model_name in dairai_items:
                label = predict_label(user_input, model_name)
                display_name = get_display_name(model_name)
                print(f"{display_name:<{DISPLAY_NAME_WIDTH}}: {label}")

        else:
            print("Usage: python predict.py --text <sentence> | python predict.py --file <input_file>")
            sys.exit(1)

    except Exception as e:
        print("Failed to run prediction.")
        print(type(e).__name__, e)
