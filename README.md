# 🌿 Plant Disease Detection using CNN

Deep learning project (Machine Learning 2) that classifies plant leaf images into
**38 classes** of healthy and diseased crops using a Convolutional Neural Network
with transfer learning (MobileNetV2).

## Features
- Transfer learning with **MobileNetV2** (two-phase: train head, then fine-tune)
- Simple **baseline CNN** trained from scratch for comparison
- Data augmentation built into the model (flip, rotation, zoom, contrast)
- Evaluation: accuracy, per-class precision/recall/F1, confusion matrix
- **Streamlit web app** to upload a leaf photo and get predictions

## Project structure
```
plant-disease-detection/
├── app/streamlit_app.py     # web demo
├── data/README.md           # how to download PlantVillage
├── models/                  # trained model + class_names.json
├── results/                 # curves, confusion matrix, report
├── src/
│   ├── config.py            # paths and hyper-parameters
│   ├── data.py              # dataset loading + train/val/test split
│   ├── model.py             # MobileNetV2 and baseline CNN
│   ├── train.py             # training script
│   ├── evaluate.py          # test-set evaluation
│   └── predict.py           # single-image prediction
├── requirements.txt
└── LICENSE
```

## Setup
```bash
git clone https://github.com/<your-username>/plant-disease-detection.git
cd plant-disease-detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset
Download PlantVillage from Kaggle - see [data/README.md](data/README.md).
The data is split 70% train / 15% validation / 15% test.

## Usage
```bash
python -m src.train                      # train MobileNetV2 (recommended)
python -m src.train --model baseline     # train the baseline CNN
python -m src.evaluate                   # test accuracy, report, confusion matrix
python -m src.predict path/to/leaf.jpg   # predict one image
streamlit run app/streamlit_app.py       # launch the web app
```

## Method
1. **Preprocessing:** images resized to 224x224; pixels rescaled inside the model.
2. **Augmentation:** random flips, rotation, zoom and contrast to reduce overfitting.
3. **Phase 1:** MobileNetV2 (ImageNet weights) frozen; train the new softmax head.
4. **Phase 2:** unfreeze the top 30 layers and fine-tune with learning rate 1e-5.
5. **Callbacks:** model checkpointing, early stopping, learning-rate reduction.

## Results
After training, fill in your own numbers from `results/classification_report.txt`:

| Model | Test accuracy |
|-------|---------------|
| Baseline CNN | _your result_ |
| MobileNetV2 (transfer learning) | _your result_ |

Training curves: `results/training_curves.png` - Confusion matrix: `results/confusion_matrix.png`

## Limitations
PlantVillage images are taken in lab conditions on plain backgrounds, so accuracy
on real field photos will be lower. Possible improvements: train on field images,
Grad-CAM visualisation, deployment as a mobile app (TensorFlow Lite).

## License
MIT
