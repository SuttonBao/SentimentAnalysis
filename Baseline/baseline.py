from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from Baseline.vectorizer import Vectorizer
from dataset import Dataset


class Baseline:
    def __init__(self, dataset: Dataset):
        self.baseline_model = LogisticRegression()
        self.vectorizer = Vectorizer()
        self.dataset = dataset
    
    def train(self, X_column_name = "text"):
        X, y = Dataset.get_X_y_sets(self.dataset.training, X_column_name)
        
        X_vectorized = self.vectorizer.fit_and_transform(X)
        self.baseline_model.fit(X_vectorized, y)
    
    def validation(self, X_column_name = "text"):
        X, y = Dataset.get_X_y_sets(self.dataset.validation, X_column_name)
        X_vectorized = self.vectorizer.transform(X)
        self.baseline_model.predict(X_vectorized)
    
    def test(self, X_column_name = "text"):
        X, y = Dataset.get_X_y_sets(self.dataset.test, X_column_name)
        X_vectorized = self.vectorizer.transform(X)
        test_preds = self.baseline_model.predict(X_vectorized)