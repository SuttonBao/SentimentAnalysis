import sys
from Baseline.baseline import Baseline, Baseline_Model_Name
from Lexicon.NRC import NRC
from Lexicon.VADER import VADER
from Models.bert_model import BertPretrainedModel, BertModel, BertLoraModel
from Models.roberta_model import RobertaPretrainedModel, RobertaModel, RobertaLoraModel
from constants import DATASET_NAME_DAIR_AI, DATASET_NAME_SST2
from dataset import Dataset
from shared_functions import generate_comparison_table, report_metrics, report_prediction

def baseline(dair_ai_dataset: Dataset, sst2_dataset: Dataset):
    baseline_da = Baseline(dair_ai_dataset, Baseline_Model_Name.DAIR_AI)
    baseline_da.train()
    baseline_da.validation()
    baseline_da.test()
    
    baseline_sst2 = Baseline(sst2_dataset, Baseline_Model_Name.SST2)
    baseline_sst2.train()
    baseline_sst2.validation()
    baseline_sst2.test()


def lexicon_analysis(dair_ai_dataset: Dataset, sst2_dataset: Dataset):
    sst2_X, sst2_y = Dataset.get_X_y_sets(sst2_dataset.test,  "sentence")
    dair_ai_X, dair_ai_y = Dataset.get_X_y_sets(dair_ai_dataset.test,  "text")
    
    vader = VADER()
    
    sst2_predicted_labels = vader.analyse_sentiment_for_list_of_sentences(sst2_X)
    report_metrics('lexicon_VADER_metrics', sst2_y, sst2_predicted_labels)
    report_prediction('lexicon_VADER_predictions', sst2_dataset.test, sst2_predicted_labels)
    
    nrc = NRC()
    dair_ai_predicted_labels = nrc.analyse_emotion_for_list_of_sentences(dair_ai_X)
    report_metrics('lexicon_NRC_metrics', dair_ai_y, dair_ai_predicted_labels)
    report_prediction('lexicon_NRC_predictions', dair_ai_dataset.test, dair_ai_predicted_labels)


def sst2_models(sst2_dataset: Dataset):
    bert_pretrained = BertPretrainedModel(sst2_dataset)
    bert_pretrained.train()
    bert_pretrained.validation()
    bert_pretrained.test()

    roberta_pretrained = RobertaPretrainedModel(sst2_dataset)
    roberta_pretrained.train()
    roberta_pretrained.validation()
    roberta_pretrained.test()

    bert = BertModel(sst2_dataset)
    bert.train()
    bert.validation()
    bert.test()

    roberta = RobertaModel(sst2_dataset)
    roberta.train()
    roberta.validation()
    roberta.test()

    bert_lora = BertLoraModel(sst2_dataset)
    bert_lora.train()
    bert_lora.validation()
    bert_lora.test()

    roberta_lora = RobertaLoraModel(sst2_dataset)
    roberta_lora.train()
    roberta_lora.validation()
    roberta_lora.test()

def dair_ai_pretrained_models(dair_ai_dataset: Dataset):
    """
    Run pre-trained BERT and RoBERTa on the Dair-AI dataset.
    """
    bert_dairai_pretrained = BertDairAIPretrainedModel(dair_ai_dataset)
    bert_dairai_pretrained.train()
    bert_dairai_pretrained.validation()
    bert_dairai_pretrained.test()

    roberta_dairai_pretrained = RobertaDairAIPretrainedModel(dair_ai_dataset)
    roberta_dairai_pretrained.train()
    roberta_dairai_pretrained.validation()
    roberta_dairai_pretrained.test()

def dair_ai_models(dair_ai_dataset: Dataset):
    """
    Run fine-tuned BERT and RoBERTa on the Dair-AI dataset.
    """
    bert_dairai = BertDairAIModel(dair_ai_dataset)
    bert_dairai.train(learning_rate=5e-5, num_train_epochs=5, weight_decay=0.01)
    bert_dairai.validation()
    bert_dairai.test()

    roberta_dairai = RobertaDairAIModel(dair_ai_dataset)
    roberta_dairai.train(learning_rate=5e-5, num_train_epochs=5, weight_decay=0.01)
    roberta_dairai.validation()
    roberta_dairai.test()


def main():
    dair_ai_dataset = Dataset.download_dataset(DATASET_NAME_DAIR_AI)
    sst2_dataset = Dataset.download_sst2_dataset(DATASET_NAME_SST2)

    baseline(dair_ai_dataset, sst2_dataset)
    lexicon_analysis(dair_ai_dataset, sst2_dataset)
    # sst2_models(sst2_dataset)
    # dair_ai_pretrained_models(dair_ai_dataset)
    # dair_ai_models(dair_ai_dataset)
    generate_comparison_table(STT2_Metrics, "SST2_Comparison_Table.csv")
    generate_comparison_table(DAIR_AI_Metrics, "DairAI_Comparison_Table.csv")
    return 0

if __name__ == "__main__":
    sys.exit(main())