from datasets import load_dataset;
import pandas as pd
from sklearn.model_selection import train_test_split

from constants import Constants

class Dataset:
    def __init__(self, training_set, validation_set, test_set):
        self.training = training_set
        self.validation = validation_set
        self.test = test_set

    @staticmethod
    def download_dataset(dataset_name):
        ds = load_dataset(dataset_name).with_format('pandas')
        
        training = ds['train'][:]
        validation = ds['validation'][:]
        test = ds['test'][:]
            
        data_set = Dataset(training, validation, test)
        return data_set
    
    @staticmethod
    def download_sst2_dataset(dataset_name):
        ds = load_dataset(dataset_name).with_format('pandas')
        
        training = ds['train'][:]
        validation = ds['validation'][:]
        
        train_val_combined = pd.concat([training, validation], ignore_index=True)    
                
        train_val, test = train_test_split(train_val_combined, test_size=0.15, random_state=Constants.RANDOM_VALUE, stratify=train_val_combined['label'])

        training, validation = train_test_split(train_val,  test_size=0.2, random_state=Constants.RANDOM_VALUE, stratify=train_val['label'])
        
        data_set = Dataset(training, validation, test)
        return data_set
    
    @staticmethod
    def get_X_y_sets(dataset, X_column_name):
        X = dataset[X_column_name]
        y = dataset['label']
        
        return X, y
    
    