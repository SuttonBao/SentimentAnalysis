from pathlib import Path
from collections import Counter
import numpy as np

from datasets import load_dataset
from model_utils import load_model_and_tokenizer, predict


# ======================
# CONFIG
# ======================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Analyze two best finetuned models
MODEL_CONFIG = {
    "BERT Finetuned": {
        "key": "bert_finetuned",
        "local": PROJECT_ROOT / "models_DairAI" / "bert_finetuned_best",
    },
    "RoBERTa Finetuned": {
        "key": "roberta_finetuned",
        "local": PROJECT_ROOT / "models_DairAI" / "roberta_finetuned_best",
    },
}

# Number of misclassified examples
NUM_SAMPLES_TO_SHOW = 20

# Number of most common error pairs to print
TOP_ERROR_TYPES = 10


# ======================
# LOAD DATA
# ======================
print("Loading dataset...")
dataset = load_dataset("dair-ai/emotion")
test_dataset = dataset["test"]

texts = test_dataset["text"]
true_labels = np.array(test_dataset["label"])
label_names = test_dataset.features["label"].names


# ======================
# ANALYSIS FUNCTION
# ======================
def analyze_model(model_name, model_key, local_path):
    """Run qualitative analysis for one model."""
    print(f"\n{'=' * 70}")
    print(f"Analyzing: {model_name}")
    print(f"{'=' * 70}")

    # Load model and tokenizer
    tokenizer, model = load_model_and_tokenizer(model_key, local_path)

    # Predict labels for the test set
    preds = predict(model, tokenizer, texts)

    # Store all misclassified examples
    errors = []
    error_pairs = Counter()

    for i in range(len(texts)):
        if preds[i] != true_labels[i]:
            true_name = label_names[true_labels[i]]
            pred_name = label_names[preds[i]]

            errors.append({
                "text": texts[i],
                "true": true_name,
                "pred": pred_name,
            })

            error_pairs[(true_name, pred_name)] += 1

    print(f"Total test samples      : {len(texts)}")
    print(f"Total misclassified     : {len(errors)}")
    print(f"Misclassification ratio : {len(errors) / len(texts):.4f}")

    # Print the most common error types
    print(f"\nTop {TOP_ERROR_TYPES} common error types:")
    for pair, count in error_pairs.most_common(TOP_ERROR_TYPES):
        print(f"True: {pair[0]:<10} -> Pred: {pair[1]:<10} | Count: {count}")

    # Print some example errors
    print(f"\nSample misclassified examples (showing up to {NUM_SAMPLES_TO_SHOW}):\n")
    for idx, err in enumerate(errors[:NUM_SAMPLES_TO_SHOW], start=1):
        print(f"[{idx}]")
        print(f"Text : {err['text']}")
        print(f"True : {err['true']}")
        print(f"Pred : {err['pred']}")
        print("-" * 70)

    return {
        "errors": errors,
        "error_pairs": error_pairs,
        "preds": preds,
    }


# ======================
# RUN ANALYSIS
# ======================
results = {}

for model_name, cfg in MODEL_CONFIG.items():
    results[model_name] = analyze_model(
        model_name=model_name,
        model_key=cfg["key"],
        local_path=cfg["local"],
    )


# ======================
# COMPARE COMMON ERRORS
# ======================
print(f"\n{'=' * 70}")
print("Cross-model comparison of common error types")
print(f"{'=' * 70}")

bert_errors = results["BERT Finetuned"]["error_pairs"]
roberta_errors = results["RoBERTa Finetuned"]["error_pairs"]

all_pairs = set(bert_errors.keys()) | set(roberta_errors.keys())

comparison = []
for pair in all_pairs:
    comparison.append((
        pair,
        bert_errors.get(pair, 0),
        roberta_errors.get(pair, 0),
        bert_errors.get(pair, 0) - roberta_errors.get(pair, 0),
    ))

# Sort by absolute difference to show biggest changes
comparison.sort(key=lambda x: abs(x[3]), reverse=True)

print("\nTop differing error types between BERT and RoBERTa:")
for pair, bert_count, roberta_count, diff in comparison[:TOP_ERROR_TYPES]:
    print(
        f"True: {pair[0]:<10} -> Pred: {pair[1]:<10} | "
        f"BERT: {bert_count:<3} | RoBERTa: {roberta_count:<3} | Diff: {diff:+d}"
    )

print("\nQualitative analysis completed.")