import sys
from Baseline.baseline import Baseline, Baseline_Model_Name
from constants import Constants
from dataset import Dataset

def baseline(dair_ai_dataset, sst2_dataset):
    baseline_da = Baseline(dair_ai_dataset, Baseline_Model_Name.DAIR_AI)
    baseline_da.train()
    baseline_da.validation()
    baseline_da.test()

    baseline_sst2 = Baseline(sst2_dataset, Baseline_Model_Name.SST2)
    baseline_sst2.train()
    baseline_sst2.validation()
    baseline_sst2.test()


def main():
    sst2_dataset = Dataset.download_sst2_dataset(Constants.DATASET_NAME_SST2)
    dair_ai_dataset = Dataset.download_dataset(Constants.DATASET_NAME_DAIR_AI)
    
    baseline(dair_ai_dataset, sst2_dataset)

if __name__ == "__main__":
    sys.exit(main())