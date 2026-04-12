import csv

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from constants import RESULTS_DIR

def report_prediction(filename, test_dataset: pd.DataFrame, labels_prediction: list[int]):
    test_dataset['predicted_label'] = labels_prediction
    test_dataset['is_correct_prediction'] = (test_dataset['label'] == test_dataset['predicted_label'])
    
    csv_file = RESULTS_DIR / f'{filename}.csv'
    
    test_dataset.to_csv(csv_file, index=False)

def report_metrics(filename, true_labels, predicted_labels):
    accuracy = accuracy_score(true_labels, predicted_labels)
    precision = precision_score(true_labels, predicted_labels, average='macro', zero_division=0)
    recall = recall_score(true_labels, predicted_labels, average='macro', zero_division=0)
    f1 = f1_score(true_labels, predicted_labels, average='macro', zero_division=0)
    
    
    csv_file = RESULTS_DIR / f'{filename}.csv'
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Accuracy:', round(accuracy, 4)])
        writer.writerow(['Precision:', round(precision, 4)])
        writer.writerow(['Recall:', round(recall, 4)])
        writer.writerow(['F1:', round(f1, 4)])