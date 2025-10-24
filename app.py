import streamlit as st
import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import os


st.set_page_config(
    page_title="Product Classification AI",
    page_icon="🛒",
    layout="wide"
)


st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1E88E5;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #616161;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
    .prediction-label {
        font-size: 1.2rem;
        margin-bottom: 0.5rem;
    }
    .prediction-result {
        font-size: 2.5rem;
        font-weight: bold;
        text-transform: capitalize;
    }
    .info-box {
        padding: 1rem;
        border-radius: 8px;
        background-color: #E3F2FD;
        border-left: 4px solid #1E88E5;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained ResNet18 model"""
    try:
        
        classes = ['phone', 'smart watch', 'steel watch', 'watch', 'waterbottle']
        num_classes = len(classes)
        
        
        model = models.resnet18(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        
        
        checkpoint = torch.load("product_resnet.pth", map_location="cpu")
        model.load_state_dict(checkpoint)
        model.eval()
        
        return model, classes
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None


def preprocess_image(image):
    """Preprocess the uploaded image for model prediction"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], 
                           [0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)


def predict_image(model, image, classes):
    """Make prediction on the uploaded image"""
    try:
       
        image_tensor = preprocess_image(image)
        
        
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        predicted_class = classes[predicted.item()]
        confidence_score = confidence.item() * 100
        
        
        all_probs = {classes[i]: probabilities[0][i].item() * 100 for i in range(len(classes))}
        
        return predicted_class, confidence_score, all_probs
    except Exception as e:
        st.error(f"Error during prediction: {e}")
        return None, None, None


def main():
    
    st.markdown('<div class="main-header">🛒 Product Classification AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Upload a product image and let AI identify it!</div>', unsafe_allow_html=True)
    
   
    model, classes = load_model()
    
    if model is None:
        st.error("⚠️ Could not load the model. Please ensure 'product_resnet.pth' is in the same directory.")
        return
    
    
    
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a product image...",
            type=["jpg", "jpeg", "png"],
            help="Upload an image of a product (phone, watch, smart watch, steel watch, or water bottle)"
        )
        
        if uploaded_file is not None:
           
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Image", use_container_width=True)
    
    with col2:
        st.subheader("🤖 AI Prediction")
        
        if uploaded_file is not None:
            with st.spinner("🔄 Analyzing image..."):
                predicted_class, confidence_score, all_probs = predict_image(model, image, classes)
            
            if predicted_class:
                
                st.markdown(f"""
                    <div class="prediction-box">
                        <div class="prediction-label">Predicted Product:</div>
                        <div class="prediction-result">{predicted_class}</div>
                        <div style="font-size: 1.2rem; margin-top: 0.5rem;">
                            Confidence: {confidence_score:.2f}%
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                
                st.subheader("📊 Confidence Scores")
                
                
                sorted_probs = dict(sorted(all_probs.items(), key=lambda x: x[1], reverse=True))
                
                
                for class_name, prob in sorted_probs.items():
                    st.write(f"**{class_name.capitalize()}**")
                    st.progress(prob / 100)
                    st.write(f"{prob:.2f}%")
                    st.write("")
        else:
            st.info("👆 Please upload an image to get started!")
    

if __name__ == "__main__":
    main()

