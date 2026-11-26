# Dataset: PlantVillage

Download the colour images (~54,000 leaves, 38 classes) from Kaggle:

```bash
pip install kaggle
# place your kaggle.json in ~/.kaggle/ first
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p data --unzip
```

After extraction, set `DATA_DIR` in `src/config.py` to the folder that directly
contains the class sub-folders, e.g. `data/plantvillage dataset/color`.

Expected layout:

```
color/
  Apple___Apple_scab/
  Apple___Black_rot/
  ...
  Tomato___healthy/
```
