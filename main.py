import sys
from Baseline.baseline import Baseline
from constants import Constants
from dataset import Dataset

def main():
    sst2_dataset = Dataset.download_dataset(Constants.DATASET_NAME_SST2)
    dair_ai_dataset = Dataset.download_dataset(Constants.DATASET_NAME_DAIR_AI)

    baseline = Baseline(dair_ai_dataset)
    baseline.train()
    baseline.validation()
    baseline.test()
    return 0

if __name__ == "__main__":
    sys.exit(main())