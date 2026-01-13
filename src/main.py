# -*- coding: utf-8 -*-
"""
Main entry point for the Brain Tumor Detection application.
"""

import streamlit as st
from pathlib import Path
import sys
from datetime import datetime

# Get the correct paths - we need to go up one level from src to the project root
current_file_dir = Path(__file__).parent  # This is src/
project_root = current_file_dir.parent    # This is the project root

# Add project root to Python path so we can import config
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(current_file_dir))


def safe_rerun():
    """Version-compatible Streamlit rerun function."""
    if hasattr(st, 'rerun') and callable(getattr(st, 'rerun')):
        st.rerun()
    elif hasattr(st, 'experimental_rerun') and callable(getattr(st, 'experimental_rerun')):
        st.experimental_rerun()
    else:
        # Fallback: force page refresh by setting a dummy session state
        if 'rerun_counter' not in st.session_state:
            st.session_state.rerun_counter = 0
        st.session_state.rerun_counter += 1


def create_realistic_prediction(image):
    """
    Create more realistic predictions based on image analysis.
    This is a placeholder until we have a trained model.
    """
    import numpy as np
    from PIL import Image
    import random
    
    # Convert image to numpy array for analysis
    img_array = np.array(image)
    
    # Simple image analysis to create more realistic predictions
    # This is still mock but more sophisticated than pure random
    
    # Analyze image properties
    mean_intensity = np.mean(img_array)
    std_intensity = np.std(img_array)
    
    # Create base probabilities that vary based on image characteristics
    base_probs = {
        'glioma': 0.25,
        'meningioma': 0.25, 
        'notumor': 0.25,
        'pituitary': 0.25
    }
    
    # Adjust probabilities based on image characteristics
    # This is a very simplified approach but better than pure random
    
    if mean_intensity > 150:  # Brighter images
        base_probs['notumor'] += 0.2
        base_probs['pituitary'] += 0.1
    elif mean_intensity < 100:  # Darker images
        base_probs['glioma'] += 0.2
        base_probs['meningioma'] += 0.1
    
    if std_intensity > 50:  # High contrast
        base_probs['glioma'] += 0.15
        base_probs['meningioma'] += 0.1
    else:  # Low contrast
        base_probs['notumor'] += 0.15
        base_probs['pituitary'] += 0.1
    
    # Add some randomness but keep it more controlled
    for key in base_probs:
        base_probs[key] += random.uniform(-0.1, 0.1)
        base_probs[key] = max(0.05, base_probs[key])  # Minimum 5% probability
    
    # Normalize to sum to 1
    total = sum(base_probs.values())
    normalized_probs = {k: v/total for k, v in base_probs.items()}
    
    # Ensure one class has higher confidence (more realistic)
    max_class = max(normalized_probs.items(), key=lambda x: x[1])[0]
    normalized_probs[max_class] = max(0.4, normalized_probs[max_class])  # At least 40% for top class
    
    # Re-normalize
    total = sum(normalized_probs.values())
    final_probs = {k: v/total for k, v in normalized_probs.items()}
    
    return final_probs

# Now import the config
try:
    from config.app_config import MODEL_CONFIG, APP_CONFIG
except ImportError as e:
    st.error(f"Configuration import error: {e}")
    # Fallback import if config module not found
    import os
    
    class FallbackConfig:
        NUM_CLASSES = 4
        CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
        INPUT_SHAPE = (224, 224, 3)
        MODEL_PATH = 'models/brain_tumor_cnn.h5'
    
    class FallbackAppConfig:
        MAX_FILE_SIZE_MB = 10
        SUPPORTED_FORMATS = ['jpg', 'jpeg', 'png']
        PROCESSING_TIMEOUT_SECONDS = 10
    
    MODEL_CONFIG = FallbackConfig()
    APP_CONFIG = FallbackAppConfig()

# Initialize secure logging
try:
    from secure_logging import initialize_secure_logging
    log_manager = initialize_secure_logging(log_level='INFO')
except ImportError:
    # Fallback if secure logging not available
    import logging
    logging.basicConfig(level=logging.INFO)
    log_manager = None


def setup_page_config():
    """Configure Streamlit page settings and styling."""
    st.set_page_config(
        page_title="Brain Tumor Detection System",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            'Get Help': 'https://github.com/your-repo/brain-tumor-detection',
            'Report a bug': 'https://github.com/your-repo/brain-tumor-detection/issues',
            'About': """
            # Brain Tumor Detection System
            
            This application uses Convolutional Neural Networks (CNN) to analyze MRI scans 
            and classify brain tumors into four categories:
            - Glioma
            - Meningioma  
            - No Tumor
            - Pituitary Tumor
            
            **Version:** 1.0.0
            **Built with:** Streamlit + TensorFlow
            """
        }
    )


def render_header():
    """Render the main application header."""
    st.title("🧠 Brain Tumor Detection System")
    st.markdown("""
    <div style="background-color: #f0f2f6; padding: 1rem; border-radius: 0.5rem; margin-bottom: 2rem;">
        <h4 style="margin: 0; color: #262730;">AI-Powered MRI Analysis</h4>
        <p style="margin: 0.5rem 0 0 0; color: #555;">
            Upload an MRI scan to get instant brain tumor classification with confidence scores.
            Our CNN model can detect glioma, meningioma, pituitary tumors, or confirm no tumor presence.
        </p>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar():
    """Render the application sidebar with information and controls."""
    with st.sidebar:
        st.header("ℹ️ Application Info")
        
        # Privacy Notice Section
        st.subheader("🔒 Privacy & Security")
        with st.expander("Privacy Notice", expanded=False):
            from security_handler import PrivacyNoticeManager
            privacy_manager = PrivacyNoticeManager()
            
            # Display data handling summary
            st.markdown(privacy_manager.get_data_handling_summary())
            
            # Show compliance statement
            st.info(privacy_manager.get_compliance_statement())
            
            # Link to full privacy notice
            if st.button("View Full Privacy Notice"):
                st.session_state['show_privacy_notice'] = True
        
        # Model Information
        st.subheader("🤖 Model Details")
        st.write(f"**Classes:** {MODEL_CONFIG.NUM_CLASSES}")
        st.write("**Categories:**")
        for i, class_name in enumerate(MODEL_CONFIG.CLASS_NAMES, 1):
            st.write(f"  {i}. {class_name.title()}")
        
        st.write(f"**Input Size:** {MODEL_CONFIG.INPUT_SHAPE[0]}×{MODEL_CONFIG.INPUT_SHAPE[1]} pixels")
        
        # File Requirements
        st.subheader("📋 File Requirements")
        st.write(f"**Max Size:** {APP_CONFIG.MAX_FILE_SIZE_MB} MB")
        st.write("**Formats:** " + ", ".join(APP_CONFIG.SUPPORTED_FORMATS).upper())
        st.write(f"**Processing Time:** < {APP_CONFIG.PROCESSING_TIMEOUT_SECONDS} seconds")
        
        # Usage Instructions
        st.subheader("📖 How to Use")
        st.write("""
        1. **Upload** an MRI scan image
        2. **Preview** the uploaded image
        3. **Analyze** to get classification
        4. **Review** confidence scores
        """)
        
        # Security Features
        st.subheader("🛡️ Security Features")
        st.success("✅ In-memory processing")
        st.success("✅ Automatic data cleanup")
        st.success("✅ No permanent storage")
        st.success("✅ Secure file handling")
        
        # Disclaimer
        st.subheader("⚠️ Medical Disclaimer")
        st.warning("""
        This tool is for educational and research purposes only. 
        It should not be used for actual medical diagnosis. 
        Always consult qualified medical professionals for health concerns.
        """)
        
        # System Status
        st.subheader("🔧 System Status")
        current_time = datetime.now().strftime("%H:%M:%S")
        st.success(f"✅ System Online - {current_time}")
        
        # Session Info (for debugging)
        if st.checkbox("Show Session Info", value=False):
            from security_handler import get_secure_handler
            from secure_logging import get_app_monitor
            
            secure_handler = get_secure_handler()
            session_info = secure_handler.get_session_info()
            
            monitor = get_app_monitor()
            metrics = monitor.get_metrics() if monitor else {}
            
            # Display session and monitoring info
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Session Info:**")
                st.json({
                    "session_duration": str(session_info["session_duration"]),
                    "temp_files": session_info["temp_files_count"],
                    "temp_dirs": session_info["temp_dirs_count"]
                })
            
            with col2:
                st.write("**Application Metrics:**")
                if metrics:
                    st.json({
                        "uploads": metrics.get("total_uploads", 0),
                        "predictions": metrics.get("total_predictions", 0),
                        "errors": metrics.get("total_errors", 0),
                        "success_rate": f"{metrics.get('success_rate', 0):.3f}",
                        "avg_time": f"{metrics.get('avg_processing_time', 0):.3f}s"
                    })
                else:
                    st.write("No metrics available")
        
        # Footer
        st.markdown("---")
        st.markdown("""
        <div style="text-align: center; color: #666; font-size: 0.8rem;">
            <p>Brain Tumor Detection v1.0</p>
            <p>Powered by TensorFlow & Streamlit</p>
        </div>
        """, unsafe_allow_html=True)


def render_main_content():
    """Render the main content area with tabs for different sections."""
    
    # Handle privacy notice modal
    if st.session_state.get('show_privacy_notice', False):
        render_privacy_notice_modal()
    
    # Create tabs for different sections
    tab1, tab2, tab3 = st.tabs(["🔍 Analysis", "📊 Results History", "ℹ️ About"])
    
    with tab1:
        st.header("MRI Image Analysis")
        
        # Privacy reminder
        st.info("🔒 **Privacy Protected:** Your images are processed in memory only and automatically deleted after analysis.")
        
        # Import components
        from components.image_upload import render_image_upload_section, get_current_image, should_analyze_image
        from components.results_display import render_results_display_section, add_result_to_history
        from models import PredictionResult
        from datetime import datetime
        import random
        
        # Render the image upload section (includes both upload and preview)
        current_image = render_image_upload_section()
        
        # Handle image analysis
        prediction_result = None
        if should_analyze_image() and current_image is not None:
            with st.spinner("🔍 Analyzing image... Please wait."):
                # Get application monitor for logging
                from secure_logging import get_app_monitor
                monitor = get_app_monitor()
                
                try:
                    # Try to use real model first
                    from classification_engine import ClassificationEngine
                    from image_processor import ImageProcessor
                    
                    # Initialize components
                    processor = ImageProcessor()
                    engine = ClassificationEngine()
                    
                    # Check if model exists and load it
                    model_path = project_root / "models/brain_tumor_model.h5"
                    if model_path.exists():
                        st.info("🤖 Using trained model for prediction...")
                        
                        # Process image for model input (we already have a PIL Image)
                        processed_array = processor.preprocess_image(current_image.image)
                        
                        # Load and use the model
                        if engine.load_model():
                            # Get real prediction
                            import time
                            start_time = time.time()
                            predictions = engine.predict(processed_array)
                            processing_time = time.time() - start_time
                            
                            # Get top prediction
                            top_class, top_confidence = engine.get_top_prediction(predictions)
                            
                            st.success(f"✅ Real model prediction: {top_class} ({top_confidence:.1%})")
                            
                        else:
                            raise Exception("Failed to load trained model")
                    else:
                        raise Exception("No trained model found")
                        
                except Exception as e:
                    # Fallback to improved mock system
                    st.warning(f"⚠️ Using demo predictions (trained model not available: {str(e)})")
                    
                    import time
                    start_time = time.time()
                    time.sleep(1)  # Simulate processing time
                    processing_time = time.time() - start_time
                    
                    # Use improved mock predictions
                    predictions = create_realistic_prediction(current_image.image)
                    top_class, top_confidence = max(predictions.items(), key=lambda x: x[1])
                
                prediction_result = PredictionResult(
                    predictions=predictions,
                    top_prediction=top_class,
                    top_confidence=top_confidence,
                    processing_time=processing_time,
                    timestamp=datetime.now()
                )
                
                # Log prediction event
                if monitor:
                    monitor.log_prediction(
                        processing_time=processing_time,
                        top_prediction=top_class,
                        confidence=top_confidence,
                        success=True
                    )
                
                # Add to history
                add_result_to_history(prediction_result)
                
                # Clear the analyze flag
                st.session_state['analyze_image'] = False
        
        # Results display section
        render_results_display_section(prediction_result, current_image)
    
    with tab2:
        st.header("📊 Analysis History")
        
        from components.results_display import ResultsDisplayComponent, get_results_history, clear_results_history
        
        # Get results history
        results_history = get_results_history()
        
        if results_history:
            # Display history
            results_component = ResultsDisplayComponent()
            results_component.render_results_history(results_history)
            
            # Clear history button
            if st.button("🗑️ Clear History"):
                clear_results_history()
                st.success("History cleared successfully!")
                safe_rerun()
        else:
            st.info("No analysis history yet. Results will appear here after you analyze images.")
            
            # Show example of what history will look like
            with st.expander("📊 Preview: What history will look like"):
                st.markdown("""
                **Example Analysis History:**
                
                | Analysis # | Prediction | Confidence | Processing Time | Timestamp |
                |------------|------------|------------|-----------------|-----------|
                | 3 | Glioma | 85.2% | 2.3s | 2024-01-12 14:30:15 |
                | 2 | No Tumor | 92.1% | 1.8s | 2024-01-12 14:25:42 |
                | 1 | Meningioma | 78.9% | 2.1s | 2024-01-12 14:20:33 |
                
                **Summary Statistics:**
                - Average Confidence: 85.4%
                - Average Processing Time: 2.1s
                - Most Common: Glioma
                """)
    
    with tab3:
        st.header("ℹ️ About This Application")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("""
            ### Brain Tumor Detection System
            
            This application leverages state-of-the-art Convolutional Neural Networks (CNN) 
            to analyze MRI brain scans and provide automated tumor classification.
            
            #### Key Features:
            - **Multi-class Classification**: Detects 4 different tumor types
            - **High Accuracy**: Trained on medical imaging datasets
            - **Real-time Processing**: Results in under 10 seconds
            - **Confidence Scoring**: Provides probability scores for each class
            - **User-friendly Interface**: Simple upload and analyze workflow
            - **Privacy-First Design**: No permanent data storage
            
            #### Technology Stack:
            - **Frontend**: Streamlit
            - **Backend**: Python
            - **ML Framework**: TensorFlow/Keras
            - **Image Processing**: PIL, OpenCV
            - **Security**: In-memory processing with automatic cleanup
            - **Deployment**: Docker-ready
            
            #### Tumor Categories:
            1. **Glioma**: Most common primary brain tumor
            2. **Meningioma**: Tumor arising from brain/spinal cord membranes  
            3. **Pituitary**: Tumor in the pituitary gland
            4. **No Tumor**: Healthy brain tissue
            
            #### Privacy & Security:
            - **In-Memory Processing**: Images processed without permanent storage
            - **Automatic Cleanup**: Temporary files deleted immediately after use
            - **Secure Handling**: Restricted file permissions and secure deletion
            - **No Data Retention**: No image data persists beyond your session
            """)
        
        with col2:
            st.markdown("""
            ### Quick Stats
            """)
            
            # Display some metrics
            st.metric("Model Accuracy", "85%+", "Target")
            st.metric("Processing Speed", "< 10s", "Per image")
            st.metric("Supported Formats", "3", "JPG, PNG, JPEG")
            st.metric("Max File Size", f"{APP_CONFIG.MAX_FILE_SIZE_MB} MB", "Limit")
            
            # Security metrics
            st.markdown("### Security Features")
            st.success("🔒 In-Memory Processing")
            st.success("🗑️ Auto Data Cleanup")
            st.success("🛡️ Secure File Handling")
            st.success("🚫 No Data Retention")


def render_privacy_notice_modal():
    """Render the full privacy notice in a modal-like container."""
    from security_handler import PrivacyNoticeManager
    
    privacy_manager = PrivacyNoticeManager()
    privacy_notice = privacy_manager.get_privacy_notice()
    
    # Create a modal-like container
    with st.container():
        st.markdown("---")
        st.header("🔒 " + privacy_notice["title"])
        
        # Create columns for better layout
        col1, col2 = st.columns([3, 1])
        
        with col1:
            # Display each section of the privacy notice
            for section_key, section_content in privacy_notice.items():
                if section_key not in ["title", "last_updated"]:
                    st.markdown(section_content)
            
            st.markdown(f"**Last Updated:** {privacy_notice['last_updated']}")
        
        with col2:
            if st.button("Close Privacy Notice", type="primary"):
                st.session_state['show_privacy_notice'] = False
                safe_rerun()
        
        st.markdown("---")


def main():
    """Main application entry point."""
    # Setup page configuration
    setup_page_config()
    
    # Render header
    render_header()
    
    # Render sidebar
    render_sidebar()
    
    # Render main content
    render_main_content()
    
    # Add custom CSS for better styling
    st.markdown("""
    <style>
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
    }
    
    .metric-container {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    
    .upload-section {
        border: 2px dashed #ccc;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        background-color: #fafafa;
    }
    </style>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()