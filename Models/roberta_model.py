import pickle
import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    RobertaTokenizer, RobertaForSequenceClassification,
    TrainingArguments, Trainer
)
from peft import get_peft_model, LoraConfig, TaskType
from sklearn.metrics import accuracy_score, f1_score

from dataset import Dataset
from shared_functions import report_metrics, report_prediction


class SST2TorchDataset(TorchDataset):
    """Converts text + labels into tensors for RoBERTa training."""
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


class RobertaPretrainedModel:
    """
    Pre-trained RoBERTa base model used as-is (no fine-tuning on SST-2).

    Loads roberta-base with a randomly initialised classification head.
    This serves as a baseline to show the performance gap before fine-tuning.
    Expected accuracy is ~50% (random) since the classifier head is untrained.
    """
    MODEL_NAME = 'roberta-base'

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.tokenizer = RobertaTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = RobertaForSequenceClassification.from_pretrained(self.MODEL_NAME, num_labels=2)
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
        print('Pre-trained RoBERTa (no fine-tuning): no training required.')

    def validation(self):
        print('Validating Pre-trained RoBERTa ...')
        preds = self._predict(self.val_texts)
        return accuracy_score(self.val_labels, preds)

    def test(self):
        print('Testing Pre-trained RoBERTa ...')
        preds = self._predict(self.test_texts)
        report_metrics('roberta_pretrained_metrics', self.test_labels, preds)
        report_prediction('roberta_pretrained_predictions', self.dataset.test.copy(), preds)


class RobertaModel:
    """
    Fine-tuned RoBERTa model for SST-2 sentiment classification.

    RoBERTa is a robustly optimized BERT variant trained on 10x more data
    with dynamic masking, generally outperforming BERT on sentiment tasks.

    Workflow:
        1. Tokenize SST-2 sentences using RobertaTokenizer.
        2. Fine-tune roberta-base on the training set.
        3. Evaluate on validation and test sets.
        4. Save model to ./Models/roberta_sst2_best/ and pickle metadata.
    """
    MODEL_NAME = 'roberta-base'
    SAVE_DIR = './Models/roberta_sst2_best'
    PKL_PATH = './Models/roberta_sst2.pkl'

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.tokenizer = RobertaTokenizer.from_pretrained(self.MODEL_NAME)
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
        tokenizer = RobertaTokenizer.from_pretrained(cls.SAVE_DIR)
        model = RobertaForSequenceClassification.from_pretrained(cls.SAVE_DIR)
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
        print('Training RoBERTa (fine-tuned) ...')
        self.model = RobertaForSequenceClassification.from_pretrained(
            self.MODEL_NAME, num_labels=2
        )
        self.trainer = Trainer(
            model=self.model,
            args=make_training_args('./Models/roberta_sst2_checkpoints'),
            train_dataset=self.train_data,
            eval_dataset=self.val_data,
            compute_metrics=compute_metrics,
        )
        self.trainer.train()
        self.save_model()

    def validation(self):
        print('Validating RoBERTa (fine-tuned) ...')
        output = self.trainer.predict(self.val_data)
        preds = np.argmax(output.predictions, axis=1)
        return accuracy_score(self.val_data.labels, preds)

    def test(self):
        print('Testing RoBERTa (fine-tuned) ...')
        output = self.trainer.predict(self.test_data)
        preds = np.argmax(output.predictions, axis=1)

        report_metrics('roberta_sst2_metrics', self.test_data.labels, preds)
        report_prediction('roberta_sst2_predictions', self.dataset.test.copy(), preds)


class RobertaLoraModel:
    """
    RoBERTa + LoRA fine-tuned model for SST-2 sentiment classification.

    Combines RoBERTa's stronger language representations with LoRA's
    parameter-efficient training, training only ~0.3% of parameters.
    This is an extended fine-tuning method beyond standard fine-tuning.

    Workflow:
        1. Load roberta-base and wrap with LoRA config.
        2. Fine-tune only the LoRA adapter weights.
        3. Save adapter weights to ./Models/roberta_lora_sst2_best/.
    """
    MODEL_NAME = 'roberta-base'
    SAVE_DIR = './Models/roberta_lora_sst2_best'
    PKL_PATH = './Models/roberta_lora_sst2.pkl'
    BASE_SAVE_DIR = './Models/roberta_base_sst2'

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.tokenizer = RobertaTokenizer.from_pretrained(self.MODEL_NAME)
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
        tokenizer = RobertaTokenizer.from_pretrained(cls.SAVE_DIR)
        base = RobertaForSequenceClassification.from_pretrained('roberta-base', num_labels=2)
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
        print('Training RoBERTa + LoRA ...')
        base = RobertaForSequenceClassification.from_pretrained(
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
            args=make_training_args('./Models/roberta_lora_sst2_checkpoints'),
            train_dataset=self.train_data,
            eval_dataset=self.val_data,
            compute_metrics=compute_metrics,
        )
        self.trainer.train()
        self.save_model()

    def validation(self):
        print('Validating RoBERTa + LoRA ...')
        output = self.trainer.predict(self.val_data)
        preds = np.argmax(output.predictions, axis=1)
        return accuracy_score(self.val_data.labels, preds)

    def test(self):
        print('Testing RoBERTa + LoRA ...')
        output = self.trainer.predict(self.test_data)
        preds = np.argmax(output.predictions, axis=1)

        report_metrics('roberta_lora_sst2_metrics', self.test_data.labels, preds)
        report_prediction('roberta_lora_sst2_predictions', self.dataset.test.copy(), preds)

class RobertaDairAIModel:
    """
    Fine-tuned RoBERTa model for Dair-AI classification.

    It uses the Dair-AI dataset format:
    - text column: "text"
    - label count: 6
    """

    MODEL_NAME = 'roberta-base'
    SAVE_DIR = './Models/roberta_dairai_best'
    PKL_PATH = './Models/roberta_dairai.pkl'

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.tokenizer = RobertaTokenizer.from_pretrained(self.MODEL_NAME)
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

    def train(self, learning_rate=5e-5, num_train_epochs=5, weight_decay=0.01):    # after tests, best learning rate is 5e-5, best weight decay is 0,01
        print(f'Training RoBERTa on Dair-AI ... lr={learning_rate}, epochs={num_train_epochs}, wd={weight_decay}')

        self.model = RobertaForSequenceClassification.from_pretrained(
            self.MODEL_NAME,
            num_labels=6
        )

        self.trainer = Trainer(
            model=self.model,
            args=make_tuning_training_args(
                './Models/roberta_dairai_checkpoints',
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
        print('Validating RoBERTa on Dair-AI ...')
        output = self.trainer.predict(self.val_data)
        preds = np.argmax(output.predictions, axis=1)
        return accuracy_score(self.val_data.labels, preds)

    def test(self):
        print('Testing RoBERTa on Dair-AI ...')
        output = self.trainer.predict(self.test_data)
        preds = np.argmax(output.predictions, axis=1)

        report_metrics('roberta_dairai_metrics', self.test_data.labels, preds)
        report_prediction('roberta_dairai_predictions', self.dataset.test.copy(), preds)

class RobertaDairAIPretrainedModel:
    """
    Pre-trained RoBERTa model for Dair-AI classification.

    This model freezes the RoBERTa backbone and only trains the
    classification head on the Dair-AI dataset.
    """

    MODEL_NAME = 'roberta-base'
    SAVE_DIR = './Models/roberta_dairai_pretrained_best'
    PKL_PATH = './Models/roberta_dairai_pretrained.pkl'

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.tokenizer = RobertaTokenizer.from_pretrained(self.MODEL_NAME)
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
        print('Training pre-trained RoBERTa on Dair-AI ...')
        self.model = RobertaForSequenceClassification.from_pretrained(
            self.MODEL_NAME,
            num_labels=6
        )

        # Freeze the RoBERTa backbone.
        for param in self.model.roberta.parameters():
            param.requires_grad = False

        self.trainer = Trainer(
            model=self.model,
            args=make_training_args('./Models/roberta_dairai_pretrained_checkpoints'),
            train_dataset=self.train_data,
            eval_dataset=self.val_data,
            compute_metrics=compute_metrics,
        )
        self.trainer.train()
        self.save_model()

    def validation(self):
        print('Validating pre-trained (frozen) RoBERTa on Dair-AI ...')
        output = self.trainer.predict(self.val_data)
        preds = np.argmax(output.predictions, axis=1)
        return accuracy_score(self.val_data.labels, preds)

    def test(self):
        print('Testing pre-trained (frozen) RoBERTa on Dair-AI ...')
        output = self.trainer.predict(self.test_data)
        preds = np.argmax(output.predictions, axis=1)

        report_metrics('roberta_dairai_pretrained_metrics', self.test_data.labels, preds)
        report_prediction('roberta_dairai_pretrained_predictions', self.dataset.test.copy(), preds)