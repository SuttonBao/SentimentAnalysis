from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from datasets import load_dataset
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, f1_score
from model_utils import predict, load_model_and_tokenizer


# ======================
# CONFIG
# ======================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Local paths use first if available
# Else use models in uploading Hugging Face via model_utils.py
MODEL_CONFIG = {
    "BERT Frozen": {
        "key": "bert_frozen",
        "local": PROJECT_ROOT / "models_DairAI" / "bert_frozen_best",
    },
    "BERT Finetuned": {
        "key": "bert_finetuned",
        "local": PROJECT_ROOT / "models_DairAI" / "bert_finetuned_best",
    },
    "RoBERTa Frozen": {
        "key": "roberta_frozen",
        "local": PROJECT_ROOT / "models_DairAI" / "roberta_frozen_best",
    },
    "RoBERTa Finetuned": {
        "key": "roberta_finetuned",
        "local": PROJECT_ROOT / "models_DairAI" / "roberta_finetuned_best",
    },
}

OUTPUT_DIR = PROJECT_ROOT / "plots"
OUTPUT_DIR.mkdir(exist_ok=True)


# ======================
# LOAD TEST DATA
# ======================
print("Loading dataset...")
dataset = load_dataset("dair-ai/emotion")
test_dataset = dataset["test"]

texts = test_dataset["text"]
true_labels = np.array(test_dataset["label"])
label_names = test_dataset.features["label"].names


# ======================
# RUN ALL MODELS
# ======================
print("\nRunning all models...")

all_preds = {}
all_f1 = {}

for name, cfg in MODEL_CONFIG.items():
    print(f"\nLoading {name}...")
    tokenizer, model = load_model_and_tokenizer(cfg["key"], cfg["local"])

    print(f"Predicting with {name}...")
    preds = predict(model, tokenizer, texts)

    all_preds[name] = preds
    all_f1[name] = f1_score(true_labels, preds, average="macro")

print("\nF1 scores:")
for model_name, score in all_f1.items():
    print(f"{model_name}: {score:.4f}")


# ======================
# PLOT CONFUSION MATRICES
# ======================
print("\nPlotting confusion matrices for all models...")

for name, preds in all_preds.items():
    # Use normalized confusion matrix for easier comparison
    cm = confusion_matrix(true_labels, preds, normalize="true")

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=label_names
    )
    disp.plot(xticks_rotation=45)

    plt.title(f"{name} (F1 = {all_f1[name]:.3f})")
    plt.tight_layout()

    file_name = name.lower().replace(" ", "_")
    cm_path = OUTPUT_DIR / f"cm_{file_name}.png"

    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {cm_path}")


# ======================
# PLOT F1 COMPARISON
# ======================
print("\nPlotting F1 comparison...")

model_names = list(all_f1.keys())
f1_scores = list(all_f1.values())

plt.figure(figsize=(9, 5))
bars = plt.bar(model_names, f1_scores)

plt.ylabel("Macro F1")
plt.title("Model Comparison on Dair-AI Emotion Test Set")
plt.xticks(rotation=20)
plt.ylim(0, 1)

# Add score labels above each bar
for bar, score in zip(bars, f1_scores):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        score + 0.01,
        f"{score:.3f}",
        ha="center"
    )

plt.tight_layout()

bar_path = OUTPUT_DIR / "f1_comparison_all_models.png"
plt.savefig(bar_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved: {bar_path}")


print("\nAll plots generated successfully!")