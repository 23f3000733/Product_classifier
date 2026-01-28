"""
Streamlit Demo Application for Kiryana Product Classifier

Run with: streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import torch
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.dataset import get_inference_transforms
from src.models import BaselineCNN, create_transfer_model
from src.utils import load_model


# Page configuration
st.set_page_config(
    page_title="Kiryana Product Classifier",
    page_icon="🛒",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
    .confidence-bar {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 0.5rem 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_trained_model(model_type: str):
    """Load a trained model (cached for efficiency)."""
    if model_type == "baseline":
        model_path = config.MODELS_DIR / "baseline_cnn_best.pth"
        if not model_path.exists():
            return None
        model = BaselineCNN(num_classes=config.NUM_CLASSES)
    else:
        model_path = config.MODELS_DIR / f"{model_type}_phase2_best.pth"
        if not model_path.exists():
            model_path = config.MODELS_DIR / f"{model_type}_final.pth"
        if not model_path.exists():
            return None
        model = create_transfer_model(
            model_name=model_type,
            num_classes=config.NUM_CLASSES,
            pretrained=False
        )
    
    model = load_model(model, model_path)
    model.eval()
    return model


def predict(model, image: Image.Image) -> tuple:
    """Make prediction on an image."""
    transform = get_inference_transforms()
    
    # Preprocess
    img_tensor = transform(image).unsqueeze(0).to(config.DEVICE)
    
    # Predict
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
    
    probs = probs.cpu().numpy()[0]
    pred_idx = probs.argmax()
    
    predicted_class = config.CLASSES[pred_idx]
    confidence = float(probs[pred_idx]) * 100
    all_probs = {config.CLASSES[i]: float(probs[i]) * 100 for i in range(len(config.CLASSES))}
    
    return predicted_class, confidence, all_probs


def main():
    # Header
    st.markdown('<div class="main-header">🛒 Kiryana Product Classifier</div>', 
                unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Upload a product image to classify it into categories</div>', 
                unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("⚙️ Settings")
    
    model_options = {
        "Baseline CNN": "baseline",
        "MobileNetV2 (Transfer)": "mobilenet_v2",
        "ResNet50 (Transfer)": "resnet50",
        "EfficientNet-B0 (Transfer)": "efficientnet_b0"
    }
    
    selected_model = st.sidebar.selectbox(
        "Choose Model",
        list(model_options.keys())
    )
    
    model_type = model_options[selected_model]
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📋 Categories")
    for cls in config.CLASSES:
        st.sidebar.markdown(f"- {cls.replace('_', ' ').title()}")
    
    # Load model
    model = load_trained_model(model_type)
    
    if model is None:
        st.warning(f"⚠️ Model '{selected_model}' not found. Please train the model first.")
        st.info("Run: `python src/train.py --model {'baseline' if model_type == 'baseline' else 'transfer'}`")
        return
    
    st.success(f"✅ {selected_model} loaded successfully!")
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📤 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=["jpg", "jpeg", "png"],
            help="Upload a product image to classify"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption="Uploaded Image", use_column_width=True)
    
    with col2:
        st.markdown("### 🎯 Prediction")
        
        if uploaded_file is not None:
            with st.spinner("Classifying..."):
                predicted_class, confidence, all_probs = predict(model, image)
            
            # Display prediction
            st.markdown(f"""
            <div class="prediction-box">
                <h2>{predicted_class.replace('_', ' ').title()}</h2>
                <h3>{confidence:.1f}% confidence</h3>
            </div>
            """, unsafe_allow_html=True)
            
            # Show all probabilities
            st.markdown("### 📊 All Probabilities")
            
            # Sort by probability
            sorted_probs = dict(sorted(all_probs.items(), key=lambda x: x[1], reverse=True))
            
            for class_name, prob in sorted_probs.items():
                col_a, col_b = st.columns([3, 1])
                with col_a:
                    st.progress(prob / 100)
                with col_b:
                    display_name = class_name.replace('_', ' ').title()
                    st.write(f"{display_name}: {prob:.1f}%")
        else:
            st.info("👆 Upload an image to see predictions")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #888;'>
        Built with ❤️ using PyTorch and Streamlit | Kiryana Product Classifier
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
