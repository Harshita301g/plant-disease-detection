from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Folder that directly contains the class sub-folders (see data/README.md)
DATA_DIR = ROOT / "data" / "plantvillage dataset" / "color"

MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
MODEL_PATH = MODEL_DIR / "plant_disease_model.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# 70% train / 15% validation / 15% test
VAL_TEST_SPLIT = 0.30

EPOCHS_HEAD = 5        # train only the new classifier head
EPOCHS_FINE_TUNE = 5   # then fine-tune the top of MobileNetV2
LR_HEAD = 1e-3
LR_FINE_TUNE = 1e-5
FINE_TUNE_LAYERS = 30
