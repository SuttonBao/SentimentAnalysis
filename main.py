import sys
from Baseline.baseline import Baseline
from Baseline.sst2_baseline import SST2_Baseline
from constants import Constants
from dataset import Dataset

def main():
    sst2_dataset = Dataset.download_dataset(Constants.DATASET_NAME_SST2)
    dair_ai_dataset = Dataset.download_dataset(Constants.DATASET_NAME_DAIR_AI)

    # baseline_da = Baseline(dair_ai_dataset, "dair_ai")
    # baseline_da.train()
    # baseline_da.validation()
    # baseline_da.test()
    # return 0

    baseline_sst2 = SST2_Baseline(sst2_dataset, "sst2")
    baseline_sst2.train()
    val_acc = baseline_sst2.validation()
    baseline_sst2.test()

    print(f"Validation Accuracy is {val_acc:.3f}")

if __name__ == "__main__":
    sys.exit(main())