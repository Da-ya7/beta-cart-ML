import streamlit as st
import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import os
from database import Database
from datetime import datetime


st.set_page_config(
    page_title="Product Classification AI",
    page_icon="🛒",
    layout="wide"
)


st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    
    /* Main Content Area */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 0;
    }
    
    .main-header {
        font-size: 3.5rem;
        font-weight: 800;
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
        letter-spacing: -1px;
    }
    
    .sub-header {
        font-size: 1.25rem;
        font-weight: 400;
        text-align: center;
        color: #6b7280;
        margin-bottom: 2.5rem;
        letter-spacing: -0.3px;
    }
    
    .prediction-box {
        padding: 2.5rem;
        border-radius: 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        text-align: center;
        margin: 2rem 0;
        box-shadow: 0 20px 60px rgba(102, 126, 234, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .prediction-label {
        font-size: 0.875rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 1rem;
        opacity: 0.9;
    }
    
    .prediction-result {
        font-size: 3rem;
        font-weight: 800;
        text-transform: capitalize;
        margin: 1rem 0;
        text-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
    }
    
    /* Professional Sidebar Design */
    [data-testid="stSidebar"] {
        background: #0f172a !important;
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%) !important;
    }
    
    [data-testid="stSidebar"] > div:first-child {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    }
    
    [data-testid="stSidebar"] .element-container {
        color: #e2e8f0;
    }
    
    /* Sidebar Dashboard Header */
    .sidebar-header {
        text-align: center;
        padding: 2rem 1rem 1.5rem 1rem;
        margin-bottom: 1.5rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .sidebar-header h2 {
        color: #ffffff;
        margin: 0;
        font-size: 1.5rem;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    
    .sidebar-header p {
        color: #94a3b8;
        font-size: 0.875rem;
        margin: 0.5rem 0 0 0;
    }
    
    /* User Welcome Card - Modern Dark Style */
    .user-info-box {
        padding: 1.5rem;
        border-radius: 16px;
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%);
        box-shadow: 0 10px 30px rgba(59, 130, 246, 0.3);
        margin: 0 0 1.5rem 0;
        border: 1px solid rgba(255, 255, 255, 0.1);
        position: relative;
        overflow: hidden;
    }
    
    .user-info-box::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
        pointer-events: none;
    }
    
    .user-info-box h3 {
        color: #ffffff;
        margin: 0;
        font-size: 1.125rem;
        font-weight: 600;
        position: relative;
        z-index: 1;
    }
    
    /* Statistics Card - Premium Design */
    .stat-card {
        padding: 2rem 1.5rem;
        border-radius: 16px;
        background: linear-gradient(135deg, #ec4899 0%, #f43f5e 100%);
        text-align: center;
        margin: 0 0 1.5rem 0;
        box-shadow: 0 10px 30px rgba(236, 72, 153, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.1);
        position: relative;
        overflow: hidden;
    }
    
    .stat-card::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
        pointer-events: none;
    }
    
    .stat-card h4 {
        color: #ffffff;
        margin: 0 0 1.5rem 0;
        font-size: 0.875rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        opacity: 0.9;
        position: relative;
        z-index: 1;
    }
    
    .stat-number {
        font-size: 3.5rem;
        font-weight: 800;
        color: #ffffff;
        display: block;
        line-height: 1;
        position: relative;
        z-index: 1;
        text-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
    }
    
    .stat-label {
        color: rgba(255, 255, 255, 0.8);
        font-size: 0.875rem;
        margin-top: 0.75rem;
        font-weight: 500;
        position: relative;
        z-index: 1;
    }
    
    /* Navigation Menu - Modern Cards */
    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 0.75rem;
    }
    
    [data-testid="stSidebar"] [role="radiogroup"] label {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        padding: 1rem 1.25rem;
        border-radius: 12px;
        margin: 0.5rem 0;
        border: 1px solid rgba(255, 255, 255, 0.1);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        cursor: pointer;
        display: flex;
        align-items: center;
        font-weight: 500;
        color: #e2e8f0;
        font-size: 0.9375rem;
    }
    
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(255, 255, 255, 0.1);
        border-color: rgba(255, 255, 255, 0.2);
        transform: translateX(4px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
    }
    
    [data-testid="stSidebar"] [role="radiogroup"] [data-checked="true"] {
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%);
        border-color: rgba(255, 255, 255, 0.2);
        color: #ffffff;
        box-shadow: 0 8px 20px rgba(59, 130, 246, 0.4);
    }
    
    /* Logout Button - Premium Style */
    [data-testid="stSidebar"] button {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%) !important;
        color: white !important;
        font-weight: 600 !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 12px !important;
        padding: 0.875rem 1.25rem !important;
        box-shadow: 0 8px 20px rgba(239, 68, 68, 0.3) !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        width: 100% !important;
        font-size: 0.9375rem !important;
        text-transform: none !important;
    }
    
    [data-testid="stSidebar"] button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 12px 30px rgba(239, 68, 68, 0.4) !important;
        background: linear-gradient(135deg, #dc2626 0%, #b91c1c 100%) !important;
    }
    
    /* Divider - Elegant Line */
    [data-testid="stSidebar"] hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.2), transparent);
        margin: 1.5rem 0;
    }
    
    /* History Items */
    .history-item {
        padding: 1.25rem;
        border-radius: 12px;
        background: rgba(255, 243, 224, 0.95);
        border-left: 4px solid #fb923c;
        margin: 0.75rem 0;
        color: #c2410c;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
        transition: all 0.3s ease;
    }
    
    .history-item:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
    }
    
    /* Remove Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Smooth scrolling */
    html {
        scroll-behavior: smooth;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize database
@st.cache_resource
def get_database():
    """Initialize and return database instance"""
    return Database()

# Initialize session state
def init_session_state():
    """Initialize session state variables"""
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False
    if 'user' not in st.session_state:
        st.session_state.user = None
    if 'page' not in st.session_state:
        st.session_state.page = 'login'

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


def login_page(db):
    """Display login page"""
    st.markdown('<div class="main-header">🔐 Login</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Welcome back! Please login to continue</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Enter your username")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            submit = st.form_submit_button("Login", use_container_width=True)
            
            if submit:
                if username and password:
                    success, result = db.authenticate_user(username, password)
                    if success:
                        st.session_state.logged_in = True
                        st.session_state.user = result
                        st.session_state.page = 'main'
                        st.success("✅ Login successful!")
                        st.rerun()
                    else:
                        st.error(f"❌ {result}")
                else:
                    st.warning("⚠️ Please enter both username and password")
        
        st.divider()
        st.write("Don't have an account?")
        if st.button("Sign Up", use_container_width=True):
            st.session_state.page = 'signup'
            st.rerun()


def signup_page(db):
    """Display signup page"""
    st.markdown('<div class="main-header">📝 Sign Up</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Create your account to get started</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        with st.form("signup_form"):
            username = st.text_input("Username", placeholder="Choose a username")
            email = st.text_input("Email (Optional)", placeholder="your.email@example.com")
            password = st.text_input("Password", type="password", placeholder="Create a password")
            confirm_password = st.text_input("Confirm Password", type="password", placeholder="Confirm your password")
            submit = st.form_submit_button("Create Account", use_container_width=True)
            
            if submit:
                if not username or not password:
                    st.warning("⚠️ Username and password are required")
                elif password != confirm_password:
                    st.error("❌ Passwords do not match")
                elif len(password) < 6:
                    st.error("❌ Password must be at least 6 characters long")
                else:
                    success, message = db.create_user(username, password, email if email else None)
                    if success:
                        st.success(f"✅ {message} Please login to continue.")
                        st.balloons()
                    else:
                        st.error(f"❌ {message}")
        
        st.divider()
        st.write("Already have an account?")
        if st.button("Login", use_container_width=True):
            st.session_state.page = 'login'
            st.rerun()


def show_prediction_history(db, user_id):
    """Display user's prediction history"""
    st.subheader("📜 Your Recent Predictions")
    
    predictions = db.get_user_predictions(user_id, limit=10)
    
    if predictions:
        for pred in predictions:
            with st.expander(f"🔍 {pred['predicted_class'].capitalize()} - {pred['created_at']}", expanded=False):
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.write(f"**Predicted Class:** {pred['predicted_class'].capitalize()}")
                    st.write(f"**Confidence:** {pred['confidence_score']:.2f}%")
                    if pred['image_name']:
                        st.write(f"**Image:** {pred['image_name']}")
                
                with col2:
                    st.write("**All Probabilities:**")
                    for class_name, prob in pred['all_probabilities'].items():
                        st.write(f"- {class_name.capitalize()}: {prob:.2f}%")
    else:
        st.info("📭 No predictions yet. Upload an image to get started!")


def main_app(db, user):
    """Main application page with AI prediction"""
    # Sidebar with user info
    with st.sidebar:
        # Professional Dashboard Header
        st.markdown("""
            <div class="sidebar-header">
                <h2 style="color: #ffffff; margin: 0; font-size: 1.5rem; font-weight: 700; letter-spacing: -0.5px;">
                    🛒 Dashboard
                </h2>
                <p style="color: #94a3b8; font-size: 0.875rem; margin: 0.5rem 0 0 0;">
                    Product Classification AI
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        # Modern User Welcome Card
        st.markdown(f"""
            <div class="user-info-box">
                <h3 style="color: #ffffff; margin: 0; font-size: 1.125rem; font-weight: 600; position: relative; z-index: 1;">
                    👤 Welcome, {user["username"]}!
                </h3>
            </div>
        """, unsafe_allow_html=True)
        
        # Premium Statistics Card
        stats = db.get_user_stats(user['user_id'])
        if stats:
            st.markdown(f"""
                <div class="stat-card">
                    <h4 style="color: #ffffff; margin: 0 0 1.5rem 0; font-size: 0.875rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1.2px; opacity: 0.9; position: relative; z-index: 1;">
                        📊 Total Predictions
                    </h4>
                    <span class="stat-number" style="font-size: 3.5rem; font-weight: 800; color: #ffffff; display: block; line-height: 1; position: relative; z-index: 1; text-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);">
                        {stats['total_predictions']}
                    </span>
                    <div class="stat-label" style="color: rgba(255, 255, 255, 0.8); font-size: 0.875rem; margin-top: 0.75rem; font-weight: 500; position: relative; z-index: 1;">
                        Predictions Made
                    </div>
                </div>
            """, unsafe_allow_html=True)
        
        st.divider()
        
        # Navigation
        page_option = st.radio("Navigate", ["🤖 AI Prediction", "📜 Prediction History"], label_visibility="collapsed")
        
        st.divider()
        
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.user = None
            st.session_state.page = 'login'
            st.rerun()
    
    # Load model
    model, classes = load_model()
    
    if model is None:
        st.error("⚠️ Could not load the model. Please ensure 'product_resnet.pth' is in the same directory.")
        return
    
    # Main content based on navigation
    if page_option == "🤖 AI Prediction":
        st.markdown('<div class="main-header">🛒 Product Classification AI</div>', unsafe_allow_html=True)
        st.markdown('<div class="sub-header">Upload a product image and let AI identify it!</div>', unsafe_allow_html=True)
        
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
                    # Log prediction to database
                    db.log_prediction(
                        user_id=user['user_id'],
                        image_name=uploaded_file.name,
                        predicted_class=predicted_class,
                        confidence_score=confidence_score,
                        all_probabilities=all_probs
                    )
                    
                    st.markdown(f"""
                        <div class="prediction-box">
                            <div class="prediction-label">Predicted Product:</div>
                            <div class="prediction-result">{predicted_class}</div>
                            <div style="font-size: 1.2rem; margin-top: 0.5rem;">
                                Confidence: {confidence_score:.2f}%
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    st.success("✅ Prediction saved to your history!")
                    
                    st.subheader("📊 Confidence Scores")
                    sorted_probs = dict(sorted(all_probs.items(), key=lambda x: x[1], reverse=True))
                    
                    for class_name, prob in sorted_probs.items():
                        st.write(f"**{class_name.capitalize()}**")
                        st.progress(prob / 100)
                        st.write(f"{prob:.2f}%")
                        st.write("")
            else:
                st.info("👆 Please upload an image to get started!")
    
    elif page_option == "📜 Prediction History":
        st.markdown('<div class="main-header">📜 Prediction History</div>', unsafe_allow_html=True)
        st.markdown('<div class="sub-header">View your previous AI predictions</div>', unsafe_allow_html=True)
        show_prediction_history(db, user['user_id'])


def main():
    """Main entry point of the application"""
    # Initialize session state
    init_session_state()
    
    # Get database instance
    db = get_database()
    
    # Route to appropriate page
    if not st.session_state.logged_in:
        if st.session_state.page == 'signup':
            signup_page(db)
        else:
            login_page(db)
    else:
        main_app(db, st.session_state.user)


if __name__ == "__main__":
    main()

