import streamlit as st
import pandas as pd
import numpy as np
import joblib
import yaml
import shap
import matplotlib.pyplot as plt
from pathlib import Path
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

MODEL_CONFIG = {
    'Anemia': {
        'features': ['Age', 'Sex', 'RBC', 'PCV', 'MCV', 'MCH', 'MCHC', 'RDW', 'TLC', 'PLT/mm3', 'HGB'],
        'target': 'diseased',
        'model_path': 'models/anemia/model.pkl'
    },
    'Cardiovascular': {
        'features': ['age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc', 'smoke', 'alco', 'active'],
        'target': 'cardio',
        'model_path': 'models/cardiovascular/model.pkl'
    },
    'HeartFailure': {
        'features': ['Age', 'Sex', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'ExerciseAngina', 
                    'Oldpeak', 'ChestPainType_ATA', 'ChestPainType_NAP', 'ChestPainType_TA', 
                    'RestingECG_Normal', 'RestingECG_ST', 'ST_Slope_Flat', 'ST_Slope_Up'],
        'target': 'HeartDisease',
        'model_path': 'models/heart_failure/model.pkl'
    },
    'Hepatitis': {
        'features': ['Age', 'Sex', 'ALB', 'ALP', 'ALT', 'AST', 'BIL', 'CHE', 'CHOL', 'CREA', 'GGT', 'PROT'],
        'target': 'Category',
        'model_path': 'models/hepatitis/model.pkl'
    },
    'LiverDisease': {
        'features': ['Age', 'Gender', 'Total_Bilirubin', 'Direct_Bilirubin', 'Alkaline_Phosphotase', 
                    'Alamine_Aminotransferase', 'Aspartate_Aminotransferase', 'Total_Protiens', 
                    'Albumin', 'Albumin_and_Globulin_Ratio'],
        'target': 'Dataset',
        'model_path': 'models/liver_disease/model.pkl'
    },
    'LungCancer': {
        'features': ['GENDER', 'AGE', 'SMOKING', 'YELLOW FINGERS', 'ANXIETY', 'PEER PRESSURE', 
                    'CHRONIC DISEASE', 'FATIGUE', 'ALLERGY', 'WHEEZING', 'ALCOHOL CONSUMING', 
                    'COUGHING', 'SHORTNESS OF BREATH', 'SWALLOWING DIFFICULTY', 'CHEST PAIN'],
        'target': 'LUNG_CANCER',
        'model_path': 'models/lung_cancer/model.pkl'
    },
    'Stroke': {
        'features': ['gender', 'hypertension', 'heart_disease', 'ever_married', 'work_type', 
                    'Residence_type', 'avg_glucose_level', 'bmi', 'smoking_status'],
        'target': 'stroke',
        'model_path': 'models/stroke/model.pkl'
    },
    'Thyroid': {
        'features': ['age', 'sex', 'on_thyroxine', 'query_on_thyroxine', 'on_antithyroid_medication', 
                    'sick', 'pregnant', 'thyroid_surgery', 'I131_treatment', 'query_hypothyroid', 
                    'query_hyperthyroid', 'lithium', 'goitre', 'tumor', 'hypopituitary', 'psych', 
                    'TSH', 'T3', 'TT4', 'T4U', 'FTI'],
        'target': 'target',
        'model_path': 'models/thyroid/model.pkl'
    }
}

@st.cache_resource
def load_model(disease_name):
    model_path = MODEL_CONFIG[disease_name]['model_path']
    try:
        model = joblib.load(model_path)
        return model
    except FileNotFoundError:
        st.error(f"Model file not found: {model_path}")
        return None
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

st.title("🏥 Multi-Disease Prediction System")
st.markdown("---")

st.sidebar.title("Disease Selection")
selected_disease = st.sidebar.selectbox(
    "Choose a disease to predict:",
    list(MODEL_CONFIG.keys())
)

st.sidebar.markdown("---")
st.sidebar.info(f"""
**Currently Selected:** {selected_disease}

**Features Required:** {len(MODEL_CONFIG[selected_disease]['features'])}
""")

st.header(f"{selected_disease} Prediction")

model = load_model(selected_disease)

if model is None:
    st.stop()

features = MODEL_CONFIG[selected_disease]['features']

st.subheader("Enter Patient Data")

col1, col2, col3 = st.columns(3)

input_data = {}
for idx, feature in enumerate(features):
    with [col1, col2, col3][idx % 3]:
        input_data[feature] = st.number_input(
            f"{feature}",
            value=0.0,
            format="%.2f",
            key=feature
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
                        'Probability': prediction_proba[0]
                    })
                    st.dataframe(proba_df, use_container_width=True)
            
            with col_result2:
                st.subheader("🎯 Feature Importance")
                
                try:
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(input_df)
                    
                    # Handle different SHAP output formats
                    if isinstance(shap_values, list):
                        # Multi-class: shap_values is a list of arrays, one per class
                        predicted_class = int(prediction[0])
                        shap_values_for_prediction = shap_values[predicted_class]
                        base_value = explainer.expected_value[predicted_class] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
                    else:
                        # Binary or single output
                        if len(shap_values.shape) == 3:
                            # Shape is (n_samples, n_features, n_classes) - take predicted class
                            predicted_class = int(prediction[0])
                            shap_values_for_prediction = shap_values[0, :, predicted_class]
                        elif len(shap_values.shape) == 2:
                            # Shape is (n_samples, n_features)
                            shap_values_for_prediction = shap_values[0]
                        else:
                            shap_values_for_prediction = shap_values
                        
                        base_value = explainer.expected_value[predicted_class] if isinstance(explainer.expected_value, (list, np.ndarray)) and len(explainer.expected_value) > 1 else (explainer.expected_value[0] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value)
                    
                    # Create feature importance dataframe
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
                    st.info("This may happen with certain model configurations.")
            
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
                # Create SHAP Explanation object for waterfall plot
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

st.markdown("---")
st.subheader("ℹ️ About")

col_info1, col_info2 = st.columns(2)

with col_info1:
    st.markdown(f"""
    **Disease:** {selected_disease}
    
    **Features:** {len(features)}
    
    **Model:** Random Forest
    
    **Path:** `{MODEL_CONFIG[selected_disease]['model_path']}`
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

with st.expander("📋 View All Features"):
    feature_df = pd.DataFrame({
        'Feature Name': features,
        'Index': range(len(features))
    })
    st.dataframe(feature_df, use_container_width=True)

st.markdown("---")
st.caption("Multi-Disease Prediction System | Streamlit + SHAP + scikit-learn")
