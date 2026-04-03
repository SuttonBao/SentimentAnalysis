import sys
from constants import Constants
from dataset import Dataset

def main():
    sst2_dataset = Dataset.download_dataset(Constants.DATASET_NAME_SST2)
    dair_ai_dataset = Dataset.download_dataset(Constants.DATASET_NAME_DAIR_AI)

    return 0

if __name__ == "__main__":
    sys.exit(main())