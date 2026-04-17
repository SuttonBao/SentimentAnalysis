import csv
import os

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
    

def generate_comparison_table(metrics, result_file_name):
    data_rows = []

    for item in metrics:
        file_path = os.path.join('Results', item['file_name'])
        
        if os.path.exists(file_path):
            df = pd.read_csv(file_path, header=None, names=['Metric', 'Value'])
            
            df['Metric'] = df['Metric'].str.replace(':', '', regex=False)
            
            row_data = {'Model Name': item['model_name']}
            row_data.update(dict(zip(df['Metric'], df['Value'])))
            
            data_rows.append(row_data)

        final_table = pd.DataFrame(data_rows)

    output_filename = f"Results/{result_file_name}"
    final_table.to_csv(output_filename, index=False)