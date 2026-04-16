"""
SST-2 Sentiment Analysis — Command Line Interface

Usage:
    # Single sentence
    python predict.py --text "This movie was amazing!" --model roberta

    # Input file (one sentence per line)
    python predict.py --file inputs.txt --model bert-lora

Available models:
    bert-pretrained     bert-base-uncased with no SST-2 training (random head, ~50% acc)
    roberta-pretrained  roberta-base with no SST-2 training      (random head, ~50% acc)
    bert                Fine-tuned BERT            (requires Models/bert_sst2_best/)
    roberta             Fine-tuned RoBERTa (default)(requires Models/roberta_sst2_best/)
    bert-lora           BERT + LoRA                (requires Models/bert_lora_sst2_best/)
    roberta-lora        RoBERTa + LoRA             (requires Models/roberta_lora_sst2_best/)
"""

import argparse
import sys
import torch
from pathlib import Path

LABEL_NAMES = ['Negative', 'Positive']


def load_model(model_name: str):
    if model_name == 'bert-pretrained':
        from Models.bert_model import BertPretrainedModel
        # BertPretrainedModel doesn't need a dataset for CLI use, return model/tokenizer directly
        from transformers import BertTokenizer, BertForSequenceClassification
        tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
        return model, tokenizer
    elif model_name == 'roberta-pretrained':
        from transformers import RobertaTokenizer, RobertaForSequenceClassification
        tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
        model = RobertaForSequenceClassification.from_pretrained('roberta-base', num_labels=2)
        return model, tokenizer
    elif model_name == 'bert':
        from Models.bert_model import BertModel
        instance = BertModel.load_model()
        return instance.model, instance.tokenizer
    elif model_name == 'roberta':
        from Models.roberta_model import RobertaModel
        instance = RobertaModel.load_model()
        return instance.model, instance.tokenizer
    elif model_name == 'bert-lora':
        from Models.bert_model import BertLoraModel
        instance = BertLoraModel.load_model()
        return instance.model, instance.tokenizer
    elif model_name == 'roberta-lora':
        from Models.roberta_model import RobertaLoraModel
        instance = RobertaLoraModel.load_model()
        return instance.model, instance.tokenizer


def predict(text: str, model, tokenizer) -> tuple[str, float]:
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits
    pred = torch.argmax(logits).item()
    conf = torch.softmax(logits, dim=1)[0][pred].item()
    return LABEL_NAMES[pred], conf


def main():
    parser = argparse.ArgumentParser(
        description='SST-2 Sentiment Classifier',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--text', type=str, help='Single input sentence')
    parser.add_argument('--file', type=str, help='Input file (one sentence per line)')
    parser.add_argument(
        '--model', type=str, default='roberta',
        choices=['bert-pretrained', 'roberta-pretrained', 'bert', 'roberta', 'bert-lora', 'roberta-lora'],
        help='Model to use for prediction (default: roberta)',
    )
    args = parser.parse_args()

    if not args.text and not args.file:
        parser.print_help()
        sys.exit(1)

    print(f'Loading model: {args.model} ...')
    model, tokenizer = load_model(args.model)
    model.eval()
    print('Model loaded.\n')

    if args.text:
        label, conf = predict(args.text, model, tokenizer)
        print(f'Sentiment : {label}')
        print(f'Confidence: {conf:.2%}')

    elif args.file:
        input_path = Path(args.file)
        if not input_path.exists():
            print(f"File not found: {args.file}")
            sys.exit(1)
        lines = [l.strip() for l in input_path.read_text().splitlines() if l.strip()]
        print(f'{"#":<5} {"Sentiment":<12} {"Confidence":<12} Sentence')
        print('-' * 70)
        for i, line in enumerate(lines, 1):
            label, conf = predict(line, model, tokenizer)
            print(f'{i:<5} {label:<12} {conf:<12.2%} {line}')


if __name__ == '__main__':
    main()
