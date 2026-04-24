import pickle
import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    BertTokenizer, BertForSequenceClassification,
    TrainingArguments, Trainer
)
from peft import get_peft_model, LoraConfig, TaskType
from sklearn.metrics import accuracy_score, f1_score

from dataset import Dataset
from shared_functions import report_metrics, report_prediction


class SST2TorchDataset(TorchDataset):
    """Converts text + labels into tensors for BERT/RoBERTa training."""
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.encodings = tokenizer(
            list(texts), truncation=True, padding=True, max_length=max_len
        )
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        'accuracy': accuracy_score(labels, preds),
        'f1': f1_score(labels, preds, average='macro'),
    }


def make_training_args(output_dir):
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        warmup_steps=100,
        weight_decay=0.01,
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='f1',
        logging_steps=50,
        report_to='none',
    )

# for Dair-AI finetuned models
def make_tuning_training_args(output_dir, learning_rate, num_train_epochs, weight_decay):
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=learning_rate,
        warmup_steps=100,
        weight_decay=weight_decay,
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='f1',
        logging_steps=50,
        report_to='none',
    )


class BertPretrainedModel:
    """
    Pre-trained BERT base model used as-is (no fine-tuning on SST-2).

    Loads bert-base-uncased with a randomly initialised classification head.
    This serves as a baseline to show the performance gap before fine-tuning.
    Expected accuracy is ~50% (random) since the classifier head is untrained.
    """
    MODEL_NAME = 'bert-base-uncased'

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.tokenizer = BertTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = BertForSequenceClassification.from_pretrained(self.MODEL_NAME, num_labels=2)
        self.model.eval()

        self.val_texts, self.val_labels   = Dataset.get_X_y_sets(dataset.validation, 'sentence')
        self.test_texts, self.test_labels = Dataset.get_X_y_sets(dataset.test, 'sentence')

    def _predict(self, texts):
        preds = []
        for text in texts:
            inputs = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=128)
            with torch.no_grad():
                logits = self.model(**inputs).logits
            preds.append(torch.argmax(logits).item())
        return preds

    def train(self):
        print('Pre-trained BERT (no fine-tuning): no training required.')

    def validation(self):
        print('Validating Pre-trained BERT ...')
        preds = self._predict(self.val_texts)
        return accuracy_score(self.val_labels, preds)

    def test(self):
        print('Testing Pre-trained BERT ...')
        preds = self._predict(self.test_texts)
        report_metrics('bert_pretrained_metrics', self.test_labels, preds)
        report_prediction('bert_pretrained_predictions', self.dataset.test.copy(), preds)


class BertModel:
    """
    Fine-tuned BERT model for SST-2 sentiment classification.

    Uses standard out-of-the-box fine-tuning with HuggingFace Trainer.
    The trained model and tokenizer are saved to disk after training.

    Workflow:
        1. Tokenize SST-2 sentences using BertTokenizer.
        2. Fine-tune bert-base-uncased on the training set.
        3. Evaluate on validation and test sets.
        4. Save model to ./Models/bert_sst2_best/ and pickle metadata.
    """
    MODEL_NAME = 'bert-base-uncased'
    SAVE_DIR = './Models/bert_sst2_best'
    PKL_PATH = './Models/bert_sst2.pkl'

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.tokenizer = BertTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = None
        self.trainer = None

        X_train, y_train = Dataset.get_X_y_sets(dataset.training, 'sentence')
        X_val, y_val     = Dataset.get_X_y_sets(dataset.validation, 'sentence')
        X_test, y_test   = Dataset.get_X_y_sets(dataset.test, 'sentence')

        self.train_data = SST2TorchDataset(X_train, y_train, self.tokenizer)
        self.val_data   = SST2TorchDataset(X_val,   y_val,   self.tokenizer)
        self.test_data  = SST2TorchDataset(X_test,  y_test,  self.tokenizer)

    @classmethod
    def load_model(cls):
        """Load a previously trained model from disk (no retraining needed)."""
        tokenizer = BertTokenizer.from_pretrained(cls.SAVE_DIR)
        model = BertForSequenceClassification.from_pretrained(cls.SAVE_DIR)
        instance = object.__new__(cls)
        instance.tokenizer = tokenizer
        instance.model = model
        instance.trainer = None
        return instance

    def save_model(self):
        self.model.save_pretrained(self.SAVE_DIR)
        self.tokenizer.save_pretrained(self.SAVE_DIR)
        with open(self.PKL_PATH, 'wb') as f:
            pickle.dump({'model_dir': self.SAVE_DIR}, f)

    def train(self):
        print('Training BERT (fine-tuned) ...')
        self.model = BertForSequenceClassification.from_pretrained(
            self.MODEL_NAME, num_labels=2
        )
        self.trainer = Trainer(
            model=self.model,
            args=make_training_args('./Models/bert_sst2_checkpoints'),
            train_dataset=self.train_data,
            eval_dataset=self.val_data,
            compute_metrics=compute_metrics,
        )
        self.trainer.train()
        self.save_model()

    def validation(self):
        print('Validating BERT (fine-tuned) ...')
        output = self.trainer.predict(self.val_data)
        preds = np.argmax(output.predictions, axis=1)
        return accuracy_score(self.val_data.labels, preds)

    def test(self):
        print('Testing BERT (fine-tuned) ...')
        output = self.trainer.predict(self.test_data)
        preds = np.argmax(output.predictions, axis=1)

        report_metrics('bert_sst2_metrics', self.test_data.labels, preds)
        report_prediction('bert_sst2_predictions', self.dataset.test.copy(), preds)


class BertLoraModel:
    """
    BERT + LoRA fine-tuned model for SST-2 sentiment classification.

    Uses Parameter-Efficient Fine-Tuning (PEFT) with LoRA adapters,
    training only ~0.3% of parameters instead of the full model.
    This is an extended fine-tuning method beyond standard fine-tuning.

    Workflow:
        1. Load bert-base-uncased and wrap with LoRA config.
        2. Fine-tune only the LoRA adapter weights.
        3. Save adapter weights to ./Models/bert_lora_sst2_best/.
    """
    MODEL_NAME = 'bert-base-uncased'
    SAVE_DIR = './Models/bert_lora_sst2_best'
    PKL_PATH = './Models/bert_lora_sst2.pkl'
    BASE_SAVE_DIR = './Models/bert_base_sst2'

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.tokenizer = BertTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = None
        self.trainer = None

        X_train, y_train = Dataset.get_X_y_sets(dataset.training, 'sentence')
        X_val, y_val     = Dataset.get_X_y_sets(dataset.validation, 'sentence')
        X_test, y_test   = Dataset.get_X_y_sets(dataset.test, 'sentence')

        self.train_data = SST2TorchDataset(X_train, y_train, self.tokenizer)
        self.val_data   = SST2TorchDataset(X_val,   y_val,   self.tokenizer)
        self.test_data  = SST2TorchDataset(X_test,  y_test,  self.tokenizer)

    @classmethod
    def load_model(cls):
        """Load a previously trained LoRA model from disk (no retraining needed)."""
        from peft import PeftModel
        tokenizer = BertTokenizer.from_pretrained(cls.SAVE_DIR)
        base = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
        model = PeftModel.from_pretrained(base, cls.SAVE_DIR)
        instance = object.__new__(cls)
        instance.tokenizer = tokenizer
        instance.model = model
        instance.trainer = None
        return instance

    def save_model(self):
        self.model.save_pretrained(self.SAVE_DIR)
        self.tokenizer.save_pretrained(self.SAVE_DIR)
        with open(self.PKL_PATH, 'wb') as f:
            pickle.dump({
                'model_dir': self.SAVE_DIR,
                'based_model_dir': self.BASE_SAVE_DIR
            }, f)

    def train(self):
        print('Training BERT + LoRA ...')
        base = BertForSequenceClassification.from_pretrained(
            self.MODEL_NAME, num_labels=2
        )
        # save base model
        base.save_pretrained(self.BASE_SAVE_DIR)
        self.tokenizer.save_pretrained(self.BASE_SAVE_DIR)

        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=8,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=['query', 'value'],
        )
        self.model = get_peft_model(base, lora_config)
        self.model.print_trainable_parameters()

        self.trainer = Trainer(
            model=self.model,
            args=make_training_args('./Models/bert_lora_sst2_checkpoints'),
            train_dataset=self.train_data,
            eval_dataset=self.val_data,
            compute_metrics=compute_metrics,
        )
        self.trainer.train()
        self.save_model()

    def validation(self):
        print('Validating BERT + LoRA ...')
        output = self.trainer.predict(self.val_data)
        preds = np.argmax(output.predictions, axis=1)
        return accuracy_score(self.val_data.labels, preds)

    def test(self):
        print('Testing BERT + LoRA ...')
        output = self.trainer.predict(self.test_data)
        preds = np.argmax(output.predictions, axis=1)

        report_metrics('bert_lora_sst2_metrics', self.test_data.labels, preds)
        report_prediction('bert_lora_sst2_predictions', self.dataset.test.copy(), preds)

class BertDairAIModel:
    """
    Fine-tuned BERT model for Dair-AI classification.

    It uses the Dair-AI dataset format:
    - text column: "text"
    - label count: 6
    """

    MODEL_NAME = 'bert-base-uncased'
    SAVE_DIR = './Models/bert_dairai_best'
    PKL_PATH = './Models/bert_dairai.pkl'

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.tokenizer = BertTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = None
        self.trainer = None

        # Dair-AI uses the "text" column instead of "sentence".
        X_train, y_train = Dataset.get_X_y_sets(dataset.training, 'text')
        X_val, y_val     = Dataset.get_X_y_sets(dataset.validation, 'text')
        X_test, y_test   = Dataset.get_X_y_sets(dataset.test, 'text')

        self.train_data = SST2TorchDataset(X_train, y_train, self.tokenizer)
        self.val_data   = SST2TorchDataset(X_val,   y_val,   self.tokenizer)
        self.test_data  = SST2TorchDataset(X_test,  y_test,  self.tokenizer)

    def save_model(self):
        self.model.save_pretrained(self.SAVE_DIR)
        self.tokenizer.save_pretrained(self.SAVE_DIR)
        with open(self.PKL_PATH, 'wb') as f:
            pickle.dump({'model_dir': self.SAVE_DIR}, f)

    def train(self, learning_rate=5e-5, num_train_epochs=5, weight_decay=0.01):    # after tests, best learning rate is 5e-5, best weight decay is 0.01
        print(f'Training BERT on Dair-AI ... lr={learning_rate}, epochs={num_train_epochs}, wd={weight_decay}')

        self.model = BertForSequenceClassification.from_pretrained(
            self.MODEL_NAME,
            num_labels=6
        )

        self.trainer = Trainer(
            model=self.model,
            args=make_tuning_training_args(
                './Models/bert_dairai_checkpoints',
                learning_rate=learning_rate,
                num_train_epochs=num_train_epochs,
                weight_decay=weight_decay
            ),
            train_dataset=self.train_data,
            eval_dataset=self.val_data,
            compute_metrics=compute_metrics,
        )

        self.trainer.train()
        self.save_model()

    def validation(self):
        print('Validating BERT on Dair-AI ...')
        output = self.trainer.predict(self.val_data)
        preds = np.argmax(output.predictions, axis=1)
        return accuracy_score(self.val_data.labels, preds)

    def test(self):
        print('Testing BERT on Dair-AI ...')
        output = self.trainer.predict(self.test_data)
        preds = np.argmax(output.predictions, axis=1)

        report_metrics('bert_dairai_metrics', self.test_data.labels, preds)
        report_prediction('bert_dairai_predictions', self.dataset.test.copy(), preds)

class BertDairAIPretrainedModel:
    """
    Pre-trained BERT model for Dair-AI classification.

    This model freezes the BERT backbone and only trains the
    classification head on the Dair-AI dataset.
    """

    MODEL_NAME = 'bert-base-uncased'
    SAVE_DIR = './Models/bert_dairai_pretrained_best'
    PKL_PATH = './Models/bert_dairai_pretrained.pkl'

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.tokenizer = BertTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = None
        self.trainer = None

        X_train, y_train = Dataset.get_X_y_sets(dataset.training, 'text')
        X_val, y_val     = Dataset.get_X_y_sets(dataset.validation, 'text')
        X_test, y_test   = Dataset.get_X_y_sets(dataset.test, 'text')

        self.train_data = SST2TorchDataset(X_train, y_train, self.tokenizer)
        self.val_data   = SST2TorchDataset(X_val,   y_val,   self.tokenizer)
        self.test_data  = SST2TorchDataset(X_test,  y_test,  self.tokenizer)

    def save_model(self):
        self.model.save_pretrained(self.SAVE_DIR)
        self.tokenizer.save_pretrained(self.SAVE_DIR)
        with open(self.PKL_PATH, 'wb') as f:
            pickle.dump({'model_dir': self.SAVE_DIR}, f)

    def train(self):
        print('Training pre-trained BERT on Dair-AI ...')
        self.model = BertForSequenceClassification.from_pretrained(
            self.MODEL_NAME,
            num_labels=6
        )

        # Freeze the BERT backbone.
        for param in self.model.bert.parameters():
            param.requires_grad = False

        self.trainer = Trainer(
            model=self.model,
            args=make_training_args('./Models/bert_dairai_pretrained_checkpoints'),
            train_dataset=self.train_data,
            eval_dataset=self.val_data,
            compute_metrics=compute_metrics,
        )
        self.trainer.train()
        self.save_model()

    def validation(self):
        print('Validating pre-trained (frozen) BERT on Dair-AI ...')
        output = self.trainer.predict(self.val_data)
        preds = np.argmax(output.predictions, axis=1)
        return accuracy_score(self.val_data.labels, preds)

    def test(self):
        print('Testing pre-trained (frozen) BERT on Dair-AI ...')
        output = self.trainer.predict(self.test_data)
        preds = np.argmax(output.predictions, axis=1)

        report_metrics('bert_dairai_pretrained_metrics', self.test_data.labels, preds)
        report_prediction('bert_dairai_pretrained_predictions', self.dataset.test.copy(), preds)