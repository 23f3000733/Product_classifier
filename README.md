# Kiryana Product Classifier 🛒

A deep learning image classification system for categorizing Kiryana (Indian grocery store) products. This project demonstrates CNN fundamentals and transfer learning using PyTorch.

## 🎯 Problem Statement

Classify product images from a Kiryana store into predefined categories:
- **rice** - Rice products (basmati, regular, etc.)
- **atta** - Wheat flour products
- **dal** - Lentils and pulses
- **oil** - Cooking oils
- **biscuits** - Biscuit packets
- **snacks** - Chips, namkeen, etc.
- **cold_drinks** - Soft drinks and beverages
- **masala** - Spices and seasonings

## 📁 Project Structure

```
Product_classifier/
├── data/
│   ├── raw/                    # Original images organized by class
│   │   ├── rice/
│   │   ├── atta/
│   │   ├── dal/
│   │   └── ...
│   ├── processed/              # Preprocessed images
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── README.md               # Data collection guidelines
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_baseline_cnn.ipynb
│   ├── 04_transfer_learning.ipynb
│   └── 05_model_comparison.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py               # Configuration settings
│   ├── dataset.py              # Dataset and DataLoader classes
│   ├── models/
│   │   ├── __init__.py
│   │   ├── baseline_cnn.py     # Custom CNN from scratch
│   │   └── transfer_model.py   # Transfer learning models
│   ├── train.py                # Training utilities
│   ├── evaluate.py             # Evaluation and metrics
│   └── utils.py                # Helper functions
├── models/                     # Saved model weights
│   └── .gitkeep
├── reports/                    # Generated analysis reports
│   ├── figures/                # Plots and visualizations
│   └── README.md               # Results summary
├── app/                        # Demo application
│   └── streamlit_app.py
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Collect Data

Place your product images in `data/raw/<class_name>/` folders:
```
data/raw/rice/img_001.jpg
data/raw/atta/img_001.jpg
...
```

### 3. Train Models

```bash
# Run data preprocessing
python src/preprocess.py

# Train baseline CNN
python src/train.py --model baseline

# Train transfer learning model
python src/train.py --model transfer
```

### 4. Demo

```bash
streamlit run app/streamlit_app.py
```

## 📊 Results

| Model | Test Accuracy | Training Time |
|-------|---------------|---------------|
| Baseline CNN | TBD | TBD |
| MobileNetV2 (Transfer) | TBD | TBD |

## 🔧 Tech Stack

- **Python 3.8+**
- **PyTorch** - Deep learning framework
- **torchvision** - Image transforms and pretrained models
- **Pillow** - Image processing
- **matplotlib/seaborn** - Visualization
- **scikit-learn** - Metrics and evaluation
- **Streamlit** - Demo application

## 📝 Milestones

- [x] **Milestone 1**: Project Setup
- [ ] **Milestone 2**: Data Collection
- [ ] **Milestone 3**: Data Preprocessing
- [ ] **Milestone 4**: Baseline CNN
- [ ] **Milestone 5**: Transfer Learning
- [ ] **Milestone 6**: Model Comparison
- [ ] **Milestone 7**: Demo Application

## 👤 Author

Kartik Sangal

## 📄 License

MIT License
