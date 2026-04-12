import pickle
from enum import Enum
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from Baseline.vectorizer import Vectorizer
from dataset import Dataset
from shared_functions import report_metrics, report_prediction


class Baseline_Model_Name(Enum):
    SST2 = "sst2"
    DAIR_AI = "dair-ai"

class Baseline:
    """
    Baseline model for sentiment classification.

    This model implements a classic machine learning pipeline using:
    - TF-IDF for feature extraction
    - Logistic Regression as the classification model

    Workflow:
        1. Raw text input is transformed into TF-IDF feature vectors using the Vectorizer.
        2. A Logistic Regression model is trained on these feature vectors.
        3. The trained model is used to predict sentiment labels.

    This baseline serves as a simple and interpretable reference for comparison
    with more advanced models such as BERT and RoBERTa.
    """
    def __init__(self, dataset: Dataset, name: Baseline_Model_Name):
        self.baseline_model = LogisticRegression()
        self.vectorizer = Vectorizer()
        self.dataset = dataset
        self.name = name.value
        self.X_column_name = "sentence" if name.value == "sst2" else "text"  # determine X column name based on dataset name

    def save_model(self):
        path = f"Models/{self.name}_baseline.pkl"
        with open(path, 'wb') as f:
            pickle.dump({
                "model": self.baseline_model,
                "vectorizer": self.vectorizer,
            }, f)

    def train(self):
        print(f"Training Baseline model for {self.name} ...")
        X, y = Dataset.get_X_y_sets(self.dataset.training, self.X_column_name)
        X_vectorized = self.vectorizer.fit_and_transform(X)
        self.baseline_model.fit(X_vectorized, y)

        self.save_model()

    def validation(self):
        print(f"Validating Baseline model for {self.name} ...")
        X, y = Dataset.get_X_y_sets(self.dataset.validation, self.X_column_name)
        X_vectorized = self.vectorizer.transform(X)
        val_preds = self.baseline_model.predict(X_vectorized)
        val_acc = accuracy_score(y, val_preds)
        return val_acc

    def test(self):
        print(f"Testing Baseline model for {self.name} ...")
        X, y = Dataset.get_X_y_sets(self.dataset.test, self.X_column_name)
        X_vectorized = self.vectorizer.transform(X)
        test_preds = self.baseline_model.predict(X_vectorized)
        
        report_metrics(f'baseline_{self.name}_metrics', y, test_preds)
        report_prediction(f'baseline_{self.name}_predictions', self.dataset.test, test_preds)

        
    def save_model(self, path="Models/sst2_baseline.pkl"):
        with open(path, 'wb') as f:
            pickle.dump({
                "model": self.baseline_model,
                "vectorizer": self.vectorizer,
            }, f)
        