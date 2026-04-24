from pathlib import Path


DATASET_NAME_SST2 = "stanfordnlp/sst2"
DATASET_NAME_DAIR_AI = "dair-ai/emotion"

RANDOM_VALUE = 42

ROOT_DIR = Path(__file__).resolve().parent

RESULTS_DIR = (ROOT_DIR / "Results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

STT2_Metrics = [
    {
        'model_name': 'Lexicon',
        'file_name':"lexicon_VADER_metrics.csv"
    },
    {
        'model_name': 'Baseline',
        'file_name':"baseline_sst2_metrics.csv"
    },
    {
        'model_name': 'BERT',
        'file_name':"bert_sst2_metrics.csv"
    },
    {
        'model_name': 'Bert-LoRA',
        'file_name':"bert_lora_sst2_metrics.csv"
    },
    {
        'model_name': 'RoBERTa',
        'file_name':"roberta_sst2_metrics.csv"
    },
    {
        'model_name': 'RoBERTa-LoRA',
        'file_name':"roberta_lora_sst2_metrics.csv"
    }
]

DAIR_AI_Metrics = [
    {
        'model_name': 'Lexicon',
        'file_name':"lexicon_NRC_metrics.csv"
    },
    {
        'model_name': 'Baseline',
        'file_name':"baseline_dair-ai_metrics.csv"
    },
    {
        'model_name': 'BERT',
        'file_name':"bert_dairai_pretrained_metrics.csv"
    },
    {
        'model_name': 'BERT fine-tuned',
        'file_name':"bert_dairai_metrics.csv"
    },
    {
        'model_name': 'RoBERTa',
        'file_name':"roberta_dairai_pretrained_metrics.csv"
    },
    {
        'model_name': 'RoBERTa fine-tuned',
        'file_name':"roberta_dairai_metrics.csv"
    }
]