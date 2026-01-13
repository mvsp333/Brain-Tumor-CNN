"""
Results Display Component for Streamlit Brain Tumor Detection Application.

This module provides comprehensive visualization of classification results including
prediction confidence scores, visual indicators, and detailed analysis information.
"""

import streamlit as st
import pandas as pd
from typing import Optional, Dict, List, Tuple
from datetime import datetime
import numpy as np
import sys
from pathlib import Path

# Add parent directories to path for proper imports
current_dir = Path(__file__).parent
src_dir = current_dir.parent
project_root = src_dir.parent

sys.path.insert(0, str(project_root))
sys.path.insert(0, str(src_dir))
sys.path.insert(0, str(current_dir))

from models import PredictionResult, ImageData

# Try to import config, use fallback if not available
try:
    from config.app_config import MODEL_CONFIG
except ImportError:
    # Fallback configuration
    class FallbackModelConfig:
        INPUT_SHAPE = (224, 224, 3)
        NUM_CLASSES = 4
        CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
    
    MODEL_CONFIG = FallbackModelConfig()

# Try to import plotly, use fallback if not available
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


class ResultsDisplayComponent:
    """
    Streamlit component for displaying brain tumor classification results.
    
    This component provides comprehensive visualization including:
    - Top prediction with confidence score
    - All class confidence scores with progress bars
    - Visual charts and indicators
    - Detailed analysis information
    - Confidence interpretation and recommendations
    """
    
    def __init__(self):
        """Initialize the results display component."""
        self.class_names = MODEL_CONFIG.CLASS_NAMES
        self.confidence_thresholds = {
            'high': 0.8,
            'medium': 0.6,
            'low': 0.4
        }
        
        # Color scheme for different tumor types
        self.class_colors = {
            'glioma': '#FF6B6B',      # Red
            'meningioma': '#4ECDC4',   # Teal
            'notumor': '#45B7D1',      # Blue
            'pituitary': '#96CEB4'     # Green
        }
    
    def _safe_float(self, value, default=0.0):
        """Safely convert a value to float."""
        try:
            return float(value)
        except (ValueError, TypeError):
            return default
    
    def _safe_percentage(self, value):
        """Safely format a value as percentage."""
        return f"{self._safe_float(value):.1%}"
    
    def render_results_section(self, 
                             prediction_result: Optional[PredictionResult],
                             image_data: Optional[ImageData]) -> None:
        """
        Render the complete results section with all visualizations.
        
        Args:
            prediction_result: The prediction results to display
            image_data: The original image data for context
        """
        st.subheader("🎯 Classification Results")
        
        if prediction_result is None:
            self._render_no_results_message()
            return
        
        # Main results layout
        col1, col2 = st.columns([2, 1])
        
        with col1:
            self._render_main_prediction(prediction_result)
            self._render_confidence_bars(prediction_result)
        
        with col2:
            self._render_confidence_chart(prediction_result)
            self._render_analysis_summary(prediction_result, image_data)
    
    def _render_no_results_message(self):
        """Display message when no results are available."""
        st.info("👆 Upload an image and click 'Analyze Image' to see classification results")
        
        # Show example of what results will look like
        with st.expander("📊 Preview: What results will look like"):
            st.markdown("""
            **Example Classification Results:**
            
            🎯 **Top Prediction:** Glioma (85.2% confidence)
            
            **All Predictions:**
            - Glioma: 85.2%
            - Meningioma: 8.7%
            - No Tumor: 4.1%
            - Pituitary: 2.0%
            
            **Confidence Level:** High ✅
            **Processing Time:** 2.3 seconds
            """)
    
    def _render_main_prediction(self, prediction_result: PredictionResult):
        """
        Render the main prediction with prominent display.
        
        Args:
            prediction_result: The prediction results
        """
        # Get confidence level and color
        confidence_level, confidence_color = self._get_confidence_level(prediction_result.top_confidence)
        
        # Main prediction card
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, {self.class_colors.get(prediction_result.top_prediction, '#6C7B7F')}20, {self.class_colors.get(prediction_result.top_prediction, '#6C7B7F')}10);
            border: 2px solid {self.class_colors.get(prediction_result.top_prediction, '#6C7B7F')};
            border-radius: 15px;
            padding: 2rem;
            margin: 1rem 0;
            text-align: center;
        ">
            <h2 style="margin: 0; color: #2E3440;">🎯 Top Prediction</h2>
            <h1 style="margin: 0.5rem 0; color: {self.class_colors.get(prediction_result.top_prediction, '#6C7B7F')}; font-size: 2.5rem;">
                {prediction_result.top_prediction.title()}
            </h1>
            <h2 style="margin: 0; color: #4C566A;">
                {self._safe_percentage(prediction_result.top_confidence)} Confidence
            </h2>
            <p style="margin: 0.5rem 0 0 0; color: {confidence_color}; font-weight: bold;">
                {confidence_level} Confidence Level
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Confidence interpretation
        self._render_confidence_interpretation(prediction_result.top_confidence, prediction_result.top_prediction)
    
    def _render_confidence_bars(self, prediction_result: PredictionResult):
        """
        Render confidence scores as progress bars for all classes.
        
        Args:
            prediction_result: The prediction results
        """
        st.markdown("### 📊 All Predictions")
        
        # Sort predictions by confidence
        sorted_predictions = prediction_result.sorted_predictions
        
        for class_name, confidence in sorted_predictions:
            # Determine if this is the top prediction
            is_top = class_name == prediction_result.top_prediction
            
            # Create progress bar with custom styling
            col1, col2, col3 = st.columns([3, 1, 1])
            
            with col1:
                # Class name with icon
                icon = "🎯" if is_top else "📍"
                st.write(f"{icon} **{class_name.title()}**")
            
            with col2:
                # Confidence percentage
                st.write(f"**{self._safe_percentage(confidence)}**")
            
            with col3:
                # Confidence level indicator
                level, color = self._get_confidence_level(confidence)
                st.markdown(f"<span style='color: {color}; font-weight: bold;'>{level}</span>", 
                           unsafe_allow_html=True)
            
            # Progress bar
            progress_color = self.class_colors.get(class_name, '#6C7B7F')
            st.progress(confidence, text=None)
            
            # Add spacing
            st.write("")
    
    def _render_confidence_chart(self, prediction_result: PredictionResult):
        """
        Render a pie chart showing confidence distribution.
        
        Args:
            prediction_result: The prediction results
        """
        st.markdown("### 🥧 Confidence Distribution")
        
        # Prepare data for pie chart
        classes = list(prediction_result.predictions.keys())
        confidences = list(prediction_result.predictions.values())
        colors = [self.class_colors.get(cls, '#6C7B7F') for cls in classes]
        
        if PLOTLY_AVAILABLE:
            # Create pie chart with plotly
            fig = go.Figure(data=[go.Pie(
                labels=[cls.title() for cls in classes],
                values=confidences,
                hole=0.4,
                marker_colors=colors,
                textinfo='label+percent',
                textposition='outside',
                hovertemplate='<b>%{label}</b><br>Confidence: %{percent}<br><extra></extra>'
            )])
            
            fig.update_layout(
                title="Classification Confidence",
                showlegend=False,
                height=300,
                margin=dict(t=50, b=0, l=0, r=0)
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            # Fallback: Use simple bar chart with streamlit
            chart_data = pd.DataFrame({
                'Class': [cls.title() for cls in classes],
                'Confidence': [conf * 100 for conf in confidences]
            })
            st.bar_chart(chart_data.set_index('Class'))
    
    def _render_analysis_summary(self, 
                               prediction_result: PredictionResult,
                               image_data: Optional[ImageData]):
        """
        Render analysis summary with metadata and recommendations.
        
        Args:
            prediction_result: The prediction results
            image_data: The original image data
        """
        st.markdown("### 📋 Analysis Summary")
        
        # Processing metrics
        st.metric("⏱️ Processing Time", f"{self._safe_float(prediction_result.processing_time):.2f}s")
        st.metric("📅 Analysis Date", prediction_result.timestamp.strftime("%Y-%m-%d"))
        st.metric("🕐 Analysis Time", prediction_result.timestamp.strftime("%H:%M:%S"))
        
        if image_data:
            st.metric("📏 Image Size", f"{image_data.size[0]}×{image_data.size[1]}")
            st.metric("📁 File Format", image_data.format.upper())
        
        # Recommendations based on confidence
        self._render_recommendations(prediction_result)
    
    def _render_confidence_interpretation(self, confidence: float, prediction: str):
        """
        Render interpretation of confidence level with medical context.
        
        Args:
            confidence: The confidence score (0-1)
            prediction: The predicted class name
        """
        level, color = self._get_confidence_level(confidence)
        
        if level == "High":
            st.success(f"✅ **High Confidence Detection**: The model is very confident in detecting {prediction}.")
        elif level == "Medium":
            st.warning(f"⚠️ **Medium Confidence Detection**: The model shows moderate confidence for {prediction}. Consider additional analysis.")
        else:
            st.error(f"❌ **Low Confidence Detection**: The model has low confidence. Results should be interpreted with caution.")
    
    def _render_recommendations(self, prediction_result: PredictionResult):
        """
        Render recommendations based on prediction results.
        
        Args:
            prediction_result: The prediction results
        """
        st.markdown("### 💡 Recommendations")
        
        confidence = prediction_result.top_confidence
        prediction = prediction_result.top_prediction
        
        if confidence >= self.confidence_thresholds['high']:
            if prediction == 'notumor':
                st.info("✅ No tumor detected with high confidence. Regular monitoring recommended.")
            else:
                st.warning(f"⚠️ {prediction.title()} detected with high confidence. Consult with a medical professional for further evaluation.")
        
        elif confidence >= self.confidence_thresholds['medium']:
            st.warning("⚠️ Moderate confidence result. Consider additional imaging or expert consultation.")
        
        else:
            st.error("❌ Low confidence result. Image quality may be insufficient or additional analysis needed.")
        
        # General recommendations
        with st.expander("📖 General Recommendations"):
            st.markdown("""
            **Important Notes:**
            - This tool is for educational and research purposes only
            - Results should not replace professional medical diagnosis
            - Always consult qualified medical professionals for health concerns
            - Consider multiple imaging modalities for comprehensive assessment
            
            **For Better Results:**
            - Use high-quality MRI scans with clear brain tissue visibility
            - Ensure proper image orientation and contrast
            - Avoid heavily compressed or low-resolution images
            """)
    
    def _get_confidence_level(self, confidence: float) -> Tuple[str, str]:
        """
        Get confidence level description and color.
        
        Args:
            confidence: Confidence score (0-1)
            
        Returns:
            Tuple[str, str]: (level_description, color)
        """
        # Ensure confidence is a float
        conf = self._safe_float(confidence)
            
        if conf >= self.confidence_thresholds['high']:
            return "High", "#28a745"  # Green
        elif conf >= self.confidence_thresholds['medium']:
            return "Medium", "#ffc107"  # Yellow
        else:
            return "Low", "#dc3545"  # Red
    
    def render_results_history(self, results_history: List[PredictionResult]):
        """
        Render a history of previous analysis results.
        
        Args:
            results_history: List of previous prediction results
        """
        st.subheader("📊 Analysis History")
        
        if not results_history:
            st.info("No previous analyses found. Results will appear here after you analyze images.")
            return
        
        # Create a DataFrame for the history
        history_data = []
        for i, result in enumerate(results_history):
            history_data.append({
                'Analysis #': len(results_history) - i,
                'Prediction': result.top_prediction.title(),
                'Confidence': self._safe_percentage(result.top_confidence),
                'Processing Time': f"{self._safe_float(result.processing_time):.2f}s",
                'Timestamp': result.timestamp.strftime("%Y-%m-%d %H:%M:%S")
            })
        
        df = pd.DataFrame(history_data)
        st.dataframe(df, use_container_width=True)
        
        # Summary statistics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            avg_confidence = np.mean([self._safe_float(r.top_confidence) for r in results_history])
            st.metric("Average Confidence", self._safe_percentage(avg_confidence))
        
        with col2:
            avg_processing_time = np.mean([r.processing_time for r in results_history])
            st.metric("Avg Processing Time", f"{avg_processing_time:.2f}s")
        
        with col3:
            most_common = max(set([r.top_prediction for r in results_history]), 
                            key=[r.top_prediction for r in results_history].count)
            st.metric("Most Common", most_common.title())


def render_results_display_section(prediction_result: Optional[PredictionResult],
                                 image_data: Optional[ImageData]) -> None:
    """
    Convenience function to render the complete results display section.
    
    Args:
        prediction_result: The prediction results to display
        image_data: The original image data for context
    """
    results_component = ResultsDisplayComponent()
    results_component.render_results_section(prediction_result, image_data)


# Session state management for results history
def add_result_to_history(prediction_result: PredictionResult):
    """Add a prediction result to the session history."""
    if 'results_history' not in st.session_state:
        st.session_state['results_history'] = []
    
    st.session_state['results_history'].append(prediction_result)
    
    # Keep only the last 10 results
    if len(st.session_state['results_history']) > 10:
        st.session_state['results_history'] = st.session_state['results_history'][-10:]


def get_results_history() -> List[PredictionResult]:
    """Get the results history from session state."""
    return st.session_state.get('results_history', [])


def clear_results_history():
    """Clear the results history."""
    if 'results_history' in st.session_state:
        del st.session_state['results_history']