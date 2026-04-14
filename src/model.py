import sys
from pathlib import Path
import torch

from model_utils import load_model_and_tokenizer

# ======================
# CONFIG
# ======================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Use best model
MODEL_KEY = "roberta_finetuned"
LOCAL_MODEL_PATH = PROJECT_ROOT / "models_DairAI" / "roberta_finetuned_best"

# Label names for the dataset
LABEL_NAMES = ["sadness", "joy", "love", "anger", "fear", "surprise"]


# ======================
# PREDICT FUNCTION
# ======================
def predict_single(text, tokenizer, model):
    """Predict emotion label for a single input sentence."""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, dim=1).item()

    return LABEL_NAMES[pred]


# ======================
# MAIN
# ======================
def main():
    # Check input
    if len(sys.argv) < 2:
        print("Usage:")
        print('  python src/model.py "your sentence here"')
        sys.exit(1)

    # Join all arguments into one sentence
    text = " ".join(sys.argv[1:])

    print("Loading model...")

    tokenizer, model = load_model_and_tokenizer(
        MODEL_KEY,
        LOCAL_MODEL_PATH
    )

    print("Running prediction...\n")

    prediction = predict_single(text, tokenizer, model)

    print(f"Input      : {text}")
    print(f"Prediction : {prediction}")


if __name__ == "__main__":
    main()