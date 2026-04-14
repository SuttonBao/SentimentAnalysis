from datasets import load_dataset
from transformers import AutoTokenizer

DATASET_NAME = "dair-ai/emotion"

def load_dataset_splits():
    return load_dataset(DATASET_NAME)

def get_label_names():
    dataset = load_dataset(DATASET_NAME)
    return dataset["train"].features["label"].names

def load_and_tokenize(model_name, max_length=128):
    dataset = load_dataset(DATASET_NAME)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length
        )

    tokenized_dataset = dataset.map(tokenize_function, batched=True)
    tokenized_dataset = tokenized_dataset.remove_columns(["text"])
    tokenized_dataset.set_format("torch")

    return tokenized_dataset, tokenizer