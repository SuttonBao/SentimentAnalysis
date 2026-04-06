from sklearn.feature_extraction.text import TfidfVectorizer

class Vectorizer:
    def __init__(self, max_features = None):
        self.vectorizer = TfidfVectorizer(max_features=max_features)
    
    def fit_and_transform(self, train_data):
        return self.vectorizer.fit_transform(train_data)
    
    def transform(self, dataset):
        return self.vectorizer.transform(dataset)
    