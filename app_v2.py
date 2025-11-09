import streamlit as st
import pandas as pd
import numpy as np
import joblib
import yaml
import shap
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Multi-Disease Prediction System",
    page_icon="🏥",
    layout="wide"
)

@st.cache_data
def load_params():
    with open('params.yaml', 'r') as f:
        return yaml.safe_load(f)

params = load_params()

# Model paths configuration
MODEL_PATHS = {
    'Anemia': 'models/anemia/model.pkl',
    'Cardiovascular': 'models/cardiovascular/model.pkl',
    'HeartFailure': 'models/heart_failure/model.pkl',
    'Hepatitis': 'models/hepatitis/model.pkl',
    'LiverDisease': 'models/liver_disease/model.pkl',
    'LungCancer': 'models/lung_cancer/model.pkl',
    'Stroke': 'models/stroke/model.pkl',
    'Thyroid': 'models/thyroid/model.pkl'
}

@st.cache_resource
def load_model(disease_name):
    model_path = MODEL_PATHS[disease_name]
    try:
        model = joblib.load(model_path)
        return model
    except FileNotFoundError:
        st.error(f"Model file not found: {model_path}")
        return None
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

@st.cache_data
def get_feature_names(disease_name):
    """Extract feature names directly from the model"""
    model = load_model(disease_name)
    if model is not None and hasattr(model, 'feature_names_in_'):
        return list(model.feature_names_in_)
    return []

st.title("🏥 Multi-Disease Prediction System")
st.markdown("---")

st.sidebar.title("Disease Selection")
selected_disease = st.sidebar.selectbox(
    "Choose a disease to predict:",
    list(MODEL_PATHS.keys())
)

# Load model and features
model = load_model(selected_disease)
features = get_feature_names(selected_disease)

if model is None or len(features) == 0:
    st.error("Could not load model or extract feature names.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.info(f"""
**Currently Selected:** {selected_disease}

**Features Required:** {len(features)}

**Model Status:** ✅ Loaded
""")

st.header(f"{selected_disease} Prediction")

st.subheader("Enter Patient Data")

# Create columns for better layout
num_cols = 3
cols = st.columns(num_cols)

input_data = {}
for idx, feature in enumerate(features):
    with cols[idx % num_cols]:
        # Clean feature name for display
        display_name = feature.replace('_', ' ').title()
        input_data[feature] = st.number_input(
            f"{display_name}",
            value=0.0,
            format="%.2f",
            key=f"input_{feature}",
            help=f"Original name: {feature}"
        )

st.markdown("---")

if st.button("🔮 Predict", type="primary"):
    input_df = pd.DataFrame([input_data])
    
    with st.spinner("Making prediction..."):
        try:
            prediction = model.predict(input_df)
            prediction_proba = model.predict_proba(input_df) if hasattr(model, 'predict_proba') else None
            
            st.success("✅ Prediction Complete!")
            
            col_result1, col_result2 = st.columns(2)
            
            with col_result1:
                st.metric("Prediction", f"{int(prediction[0])}")
                
                if prediction_proba is not None:
                    st.subheader("Prediction Probabilities")
                    proba_df = pd.DataFrame({
                        'Class': range(len(prediction_proba[0])),
                        'Probability': [f"{p:.4f}" for p in prediction_proba[0]]
                    })
                    st.dataframe(proba_df, use_container_width=True)
            
            with col_result2:
                st.subheader("🎯 Feature Importance")
                
                try:
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(input_df)
                    
                    # Handle different SHAP output formats
                    if isinstance(shap_values, list):
                        predicted_class = int(prediction[0])
                        shap_values_for_prediction = shap_values[predicted_class]
                        base_value = explainer.expected_value[predicted_class] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
                    else:
                        if len(shap_values.shape) == 3:
                            predicted_class = int(prediction[0])
                            shap_values_for_prediction = shap_values[0, :, predicted_class]
                        elif len(shap_values.shape) == 2:
                            shap_values_for_prediction = shap_values[0]
                        else:
                            shap_values_for_prediction = shap_values
                        
                        base_value = explainer.expected_value[predicted_class] if isinstance(explainer.expected_value, (list, np.ndarray)) and len(explainer.expected_value) > 1 else (explainer.expected_value[0] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value)
                    
                    importance_df = pd.DataFrame({
                        'Feature': features,
                        'Value': input_df.iloc[0].values,
                        'SHAP Value': shap_values_for_prediction
                    })
                    importance_df['Absolute Impact'] = abs(importance_df['SHAP Value'])
                    importance_df = importance_df.sort_values('Absolute Impact', ascending=False)
                    
                    st.dataframe(importance_df.head(10), use_container_width=True)
                    
                except Exception as e:
                    st.warning(f"Could not compute SHAP values: {str(e)}")
            
            # Visualization
            st.markdown("---")
            st.subheader("📊 Feature Importance Visualization")
            
            try:
                fig, ax = plt.subplots(figsize=(10, 6))
                importance_df_top = importance_df.head(10)
                colors = ['red' if x < 0 else 'green' for x in importance_df_top['SHAP Value']]
                ax.barh(importance_df_top['Feature'], importance_df_top['SHAP Value'], color=colors, alpha=0.7)
                ax.set_xlabel('SHAP Value (Impact on Prediction)', fontsize=12)
                ax.set_ylabel('Features', fontsize=12)
                ax.set_title(f'Top 10 Feature Importance for {selected_disease}', fontsize=14, fontweight='bold')
                ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close()
            except Exception as e:
                st.info(f"Visualization not available: {str(e)}")
            
            # Waterfall plot
            st.markdown("---")
            st.subheader("💧 SHAP Waterfall Plot")
            
            try:
                explanation = shap.Explanation(
                    values=shap_values_for_prediction,
                    base_values=base_value,
                    data=input_df.iloc[0].values,
                    feature_names=features
                )
                
                fig, ax = plt.subplots(figsize=(10, 8))
                shap.plots.waterfall(explanation, show=False)
                st.pyplot(fig, use_container_width=True)
                plt.close()
                
            except Exception as e:
                st.info(f"Waterfall plot not available: {str(e)}")
                
        except Exception as e:
            st.error(f"Error during prediction: {str(e)}")
            import traceback
            st.code(traceback.format_exc())

st.markdown("---")
st.subheader("ℹ️ About")

col_info1, col_info2 = st.columns(2)

with col_info1:
    st.markdown(f"""
    **Disease:** {selected_disease}
    
    **Features:** {len(features)}
    
    **Model:** Random Forest
    
    **Path:** `{MODEL_PATHS[selected_disease]}`
    """)

with col_info2:
    st.markdown("""
    **Instructions:**
    1. Select disease from sidebar
    2. Enter patient data
    3. Click 'Predict'
    4. View SHAP explanations
    
    **SHAP Values:** Green = increases risk, Red = decreases risk
    """)

with st.expander("📋 View All Features (Exact Names)"):
    feature_df = pd.DataFrame({
        'Feature Name': features,
        'Index': range(len(features))
    })
    st.dataframe(feature_df, use_container_width=True)

st.markdown("---")
st.caption("Multi-Disease Prediction System | Streamlit + SHAP + scikit-learn")
