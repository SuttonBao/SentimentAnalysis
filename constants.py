from pathlib import Path


DATASET_NAME_SST2 = "stanfordnlp/sst2"
DATASET_NAME_DAIR_AI = "dair-ai/emotion"

RANDOM_VALUE = 42

ROOT_DIR = Path(__file__).resolve().parent

RESULTS_DIR = (ROOT_DIR / "Results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)