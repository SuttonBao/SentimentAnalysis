# Frozen RoBERTa baseline
from pathlib import Path

from transformers import (
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from data_utils import load_and_tokenize, get_label_names
import json
import pickle


# ======================
# GPU CHECK
# ======================
print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())

if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))
else:
    print("Running on CPU")


# ======================
# CONFIG
# ======================
MODEL_NAME = "roberta-base"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "models_DairAI" / "roberta_frozen"
BEST_MODEL_DIR = PROJECT_ROOT / "models_DairAI" / "roberta_frozen_best"


# ======================
# METRICS
# ======================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)

    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, average="macro"),
        "recall": recall_score(labels, preds, average="macro"),
        "f1": f1_score(labels, preds, average="macro"),
    }


# ======================
# TRAINING ARGS
# ======================
def make_training_args(output_dir):
    return TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=1e-4,
        warmup_steps=100,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=1,
        report_to="none",
    )


# ======================
# MAIN TRAIN FUNCTION
# ======================
def main():
    print("\nLoading dataset...")
    label_names = get_label_names()
    num_labels = len(label_names)

    tokenized_dataset, tokenizer = load_and_tokenize(MODEL_NAME)

    print("Dataset loaded.")
    print("Labels:", label_names)

    print("\nLoading model...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        id2label={i: label for i, label in enumerate(label_names)},
        label2id={label: i for i, label in enumerate(label_names)},
    )

    print("Model loaded.")

    # ======================
    # FREEZE ROBERTA BACKBONE
    # ======================
    for param in model.roberta.parameters():
        param.requires_grad = False

    print("\nRoBERTa backbone frozen. Only classifier head will be trained.")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params}")
    print(f"Total parameters: {total_params}")

    trainer = Trainer(
        model=model,
        args=make_training_args(OUTPUT_DIR),
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )

    print("\nStart training...")
    trainer.train()

    # ======================
    # EVALUATION
    # ======================
    print("\nValidation results:")
    eval_results = trainer.evaluate()
    print(eval_results)

    print("\nTest results:")
    test_results = trainer.evaluate(tokenized_dataset["test"])
    print(test_results)

    # ======================
    # SAVE MODEL
    # ======================
    print("\nSaving model...")

    # Final model
    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    # Best model
    trainer.save_model(str(BEST_MODEL_DIR))
    tokenizer.save_pretrained(str(BEST_MODEL_DIR))

    print(f"\nModel saved to: {OUTPUT_DIR}")
    print(f"Best model saved to: {BEST_MODEL_DIR}")

    # Extra: save model as .pkl
    pkl_model_path = OUTPUT_DIR / "roberta_frozen_model.pkl"
    with open(pkl_model_path, "wb") as f:
        pickle.dump(model, f)

    best_pkl_model_path = BEST_MODEL_DIR / "roberta_frozen_best_model.pkl"
    with open(best_pkl_model_path, "wb") as f:
        pickle.dump(trainer.model, f)

    print(f"PKL model saved to: {pkl_model_path}")
    print(f"Best PKL model saved to: {best_pkl_model_path}")

    # ======================
    # SAVE METRICS
    # ======================
    metrics_path = OUTPUT_DIR / "metrics.json"

    all_metrics = {
        "validation": eval_results,
        "test": test_results,
    }

    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=4)

    best_metrics_path = BEST_MODEL_DIR / "metrics.json"

    with open(best_metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=4)

    print(f"Metrics saved to: {metrics_path} and {best_metrics_path}")


# ======================
# ENTRY
# ======================
if __name__ == "__main__":
    main()