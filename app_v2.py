import streamlit as st
import pandas as pd
import numpy as np
import joblib
import yaml
import shap
import matplotlib.pyplot as plt
import warnings

# --- NEW IMPORTS ---
import re  # For normalization and cleaning
import io
import pypdf
import pytesseract
from pdf2image import convert_from_bytes
import json
import os
from dotenv import load_dotenv
import google.generativeai as genai

warnings.filterwarnings('ignore')

# --- LOAD API KEY ---
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

if API_KEY:
    try:
        genai.configure(api_key=API_KEY)
    except Exception as e:
        st.error(f"Error configuring Google AI. Is your API key valid? Error: {e}")

st.set_page_config(
    page_title="Multi-Disease Prediction System",
    page_icon="🏥",
    layout="wide"
)

# --- (extract_text_from_pdf is unchanged) ---
@st.cache_data
def extract_text_from_pdf(pdf_file):
    pdf_bytes = pdf_file.read()
    full_text = ""
    try:
        pdf_reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        for page in pdf_reader.pages:
            full_text += page.extract_text() + "\n"
    except Exception as e:
        st.warning(f"PyPDF Error: {e}")
    try:
        images = convert_from_bytes(pdf_bytes)
        for i, image in enumerate(images):
            full_text += pytesseract.image_to_string(image) + "\n"
    except Exception as e:
        st.warning(f"Tesseract/pdf2image Error: {e}. Make sure Tesseract and Poppler are installed.")
    return full_text

# --- (parse_text_with_llm is unchanged) ---
@st.cache_data(show_spinner="Asking AI to parse report...")
def parse_text_with_llm(text, feature_list, disease_name):
    if not API_KEY:
        st.error("Google AI API Key not found. Please set GOOGLE_API_KEY in your .env file.")
        return {}
    try:
        model = genai.GenerativeModel('gemini-2.5-flash')
    except Exception as e:
        st.error(f"Error initializing LLM model: {e}")
        return {}
        
    json_template = {feature: 0.0 for feature in feature_list}
    
    prompt = f"""
    You are an expert medical data extraction assistant.
    Your task is to populate a JSON object based on the medical report text provided.
    Here is the medical report text:
    ---
    {text}
    ---
    I need you to find the numerical values from the text to fill in this *exact* JSON template.
    Your response MUST use the keys from this template exactly as written (case-sensitive).
    JSON TEMPLATE:
    {json.dumps(json_template, indent=2)}
    Please analyze the text and return *only* the completed JSON object, with the values from the text filled in.
    - If a value for a key is not found, leave it as 0.0.
    - Your response MUST be only the single, valid, raw JSON object.
    - Do not include markdown (```json), explanations, or any other text.
    """
    try:
        response = model.generate_content(prompt)
        response_text = response.text
        response_text = re.sub(r"```json\n?|```", "", response_text).strip()
        print("\n" + "="*50)
        print(f"--- RAW LLM RESPONSE (Cleaned) ---")
        print(response_text)
        print("="*50 + "\n")
        parsed_data = json.loads(response_text)
        return parsed_data
    except json.JSONDecodeError:
        st.error("AI returned invalid JSON. Could not parse fields.")
        st.text("AI Response (for debugging):")
        st.code(response_text) 
        print("\n" + "!"*50)
        print(f"--- AI RETURNED INVALID JSON ---")
        print(response_text)
        print("!"*50 + "\n")
        return {}
    except Exception as e:
        st.error(f"An error occurred while communicating with the AI: {str(e)}")
        if 'response' in locals():
            st.text("AI Response (for debugging):")
            st.code(response.text)
        return {}

# --- (load_params is unchanged) ---
@st.cache_data
def load_params():
    with open('params.yaml', 'r') as f:
        return yaml.safe_load(f)

params = load_params()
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

# --- (load_model is unchanged) ---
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

# --- (get_feature_names is unchanged) ---
@st.cache_data
def get_feature_names(disease_name):
    model = load_model(disease_name)
    if model is not None and hasattr(model, 'feature_names_in_'):
        return list(model.feature_names_in_)
    return []

st.title("🏥 Multi-Disease Prediction System")
st.markdown("---")

# --- MODIFIED: This is now just for debugging, not for filling the form ---
if 'ocr_values' not in st.session_state:
    st.session_state.ocr_values = {}
# --- END MODIFICATION ---

if 'current_disease' not in st.session_state:
    st.session_state.current_disease = None

st.sidebar.title("🧬 AI Parser Status")
if API_KEY:
    st.sidebar.success("✅ AI Parser Ready")
else:
    st.sidebar.error("❌ API Key Not Found")
    st.sidebar.info("Please add your GOOGLE_API_KEY to a .env file.")
st.sidebar.markdown("---")

st.sidebar.title("Disease Selection")
selected_disease = st.sidebar.selectbox(
    "Choose a disease to predict:",
    list(MODEL_PATHS.keys())
)

if st.session_state.current_disease != selected_disease:
    st.session_state.ocr_values = {}
    st.session_state.current_disease = selected_disease
    # Clear old widget states
    for key in st.session_state.keys():
        if key.startswith("input_"):
            del st.session_state[key]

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
st.subheader("📄 Upload Patient Report (Optional)")
st.info("Upload a PDF report to automatically fill the fields below using AI.")

uploaded_file = st.file_uploader(
    "Upload PDF", 
    type=["pdf"],
    key=f"uploader_{selected_disease}"
)

# --- MODIFIED: UPLOAD HANDLER ---
if uploaded_file is not None:
    if not API_KEY:
        st.error("Cannot process PDF: GOOGLE_API_KEY is missing.")
    else:
        with st.spinner("Step 1/2: Extracting text from PDF..."):
            full_text = extract_text_from_pdf(uploaded_file)
        
        llm_json = parse_text_with_llm(
            full_text, 
            features,
            selected_disease
        )
        
        # --- NORMALIZATION LOGIC (Unchanged) ---
        print("\n" + "="*50)
        print("--- STARTING NORMALIZATION & MAPPING ---")
        print(f"MODEL requires these features:\n{features}")
        print(f"LLM returned this raw JSON:\n{llm_json}")
        print("="*50 + "\n")
        
        def normalize_key(key):
            return re.sub(r"[/.\-_\s]", "", str(key).lower().strip())

        feature_map = {normalize_key(f): f for f in features}
        
        print(f"Created NORMALIZED_KEY -> MODEL_KEY map:\n{feature_map}\n")
        
        normalized_data = {}
        
        if not llm_json:
             print("LLM JSON is empty. Skipping loop.")
        else:
            print("--- Processing LLM Keys ---")
            for llm_key, value in llm_json.items():
                normalized_llm_key = normalize_key(llm_key)
                print(f"  Processing LLM Key: '{llm_key}' -> Normalized: '{normalized_llm_key}'")
                
                if normalized_llm_key in feature_map:
                    correct_feature_name = feature_map[normalized_llm_key]
                    try:
                        normalized_data[correct_feature_name] = float(value)
                        print(f"    ✅ MATCH! Mapping to '{correct_feature_name}' with value: {value}")
                    except (ValueError, TypeError):
                        normalized_data[correct_feature_name] = 0.0
                        print(f"    ⚠️ MATCH! But value '{value}' is invalid. Defaulting to 0.0")
                else:
                    print(f"    ❌ NO MATCH. Normalized key '{normalized_llm_key}' not in map.")
            print("--- Finished Processing Keys ---\n")
        
        # ---
        # --- *** THIS IS THE MAIN FIX *** ---
        # ---
        # Instead of saving to ocr_values, we set the state for each widget.
        
        print("--- Updating Streamlit Session State for each form widget ---")
        for feature, value in normalized_data.items():
            widget_key = f"input_{feature}"
            st.session_state[widget_key] = float(value)
            print(f"  SET: st.session_state['{widget_key}'] = {float(value)}")
        print("--- Finished updating widget states ---")

        # We save this *only* for debugging in the expander
        st.session_state.ocr_values = normalized_data
        
        if st.session_state.ocr_values:
            st.success(f"✅ AI Processed PDF. Found and mapped {len(st.session_state.ocr_values)} fields. Please review them below.")
        else:
            st.warning("AI processed the PDF, but could not map any fields to the model. Check the debug expanders.")
        
        with st.expander("Show Raw Parsed Values (from AI)"):
            st.json(llm_json)
        
        with st.expander("Show *Normalized & Mapped* Values (for Form)"):
            st.json(st.session_state.ocr_values)
            
        with st.expander("Show Raw Extracted Text (First 2000 chars)"):
            st.text(full_text[:2000] + "...")


st.subheader("Enter Patient Data")
st.markdown("Fill in the fields below, or upload a report to auto-fill.")

num_cols = 3
cols = st.columns(num_cols)

input_data = {}
for idx, feature in enumerate(features):
    with cols[idx % num_cols]:
        display_name = feature.replace('_', ' ').title()
        
        # ---
        # --- *** THIS IS THE SECOND PART OF THE FIX *** ---
        # ---
        # We REMOVE the `value=` parameter. The widget will now automatically
        # find its value from st.session_state using its `key`.
        input_data[feature] = st.number_input(
            f"{display_name}",
            # value=float(default_value),  <- THIS LINE IS REMOVED
            format="%.2f",
            key=f"input_{feature}", # This key (e.g., "input_Age") matches what we set above
            help=f"Original name: {feature}"
        )

st.markdown("---")

if st.button("🔮 Predict", type="primary"):
    # We must REBUILD input_data here from session_state
    # because the `input_data` dict above is now empty.
    
    # --- *** THIS IS THE THIRD PART OF THE FIX *** ---
    input_data_from_state = {}
    for feature in features:
        widget_key = f"input_{feature}"
        input_data_from_state[feature] = st.session_state.get(widget_key, 0.0)
    
    input_df = pd.DataFrame([input_data_from_state])
    # --- END FIX ---
    
    with st.spinner("Making prediction..."):
        try:
            prediction = model.predict(input_df)
            prediction_proba = model.predict_proba(input_df) if hasattr(model, 'predict_proba') else None
            
            st.success("✅ Prediction Complete!")
            
            col_result1, col_result2 = st.columns(2)
            
            with col_result1:
                try:
                    class_label = model.classes_[int(prediction[0])]
                except:
                    class_label = int(prediction[0])
                
                st.metric("Prediction", f"{class_label}")
                
                if prediction_proba is not None:
                    st.subheader("Prediction Probabilities")
                    try:
                        class_names = [str(c) for c in model.classes_]
                    except:
                        class_names = [f"Class {i}" for i in range(len(prediction_proba[0]))]
                        
                    proba_df = pd.DataFrame({
                        'Class': class_names,
                        'Probability': [f"{p:.4f}" for p in prediction_proba[0]]
                    })
                    # --- FIX for use_container_width ---
                    st.dataframe(proba_df, width='stretch')
            
            with col_result2:
                st.subheader("🎯 Feature Importance")
                
                try:
                    if "RandomForest" in str(type(model)) or "XGB" in str(type(model)) or "LGBM" in str(type(model)):
                        explainer = shap.TreeExplainer(model)
                    else:
                        st.warning(f"Using KernelExplainer for {type(model).__name__}. This may be slow.")
                        explainer = shap.KernelExplainer(model.predict_proba, input_df)

                    shap_values = explainer.shap_values(input_df)
                    
                    if isinstance(shap_values, list):
                        predicted_class = int(prediction[0])
                        shap_values_for_prediction = shap_values[predicted_class][0]
                        base_value = explainer.expected_value[predicted_class]
                    else:
                        if len(shap_values.shape) == 3: 
                            predicted_class = int(prediction[0])
                            shap_values_for_prediction = shap_values[0, :, predicted_class]
                            base_value = explainer.expected_value[predicted_class]
                        elif len(shap_values.shape) == 2: 
                            shap_values_for_prediction = shap_values[0]
                            base_value = explainer.expected_value
                            if isinstance(base_value, (list, np.ndarray)):
                                base_value = base_value[0]
                        else:
                            shap_values_for_prediction = shap_values
                            base_value = explainer.expected_value
                    
                    importance_df = pd.DataFrame({
                        'Feature': features,
                        'Value': input_df.iloc[0].values,
                        'SHAP Value': shap_values_for_prediction
                    })
                    importance_df['Absolute Impact'] = abs(importance_df['SHAP Value'])
                    importance_df = importance_df.sort_values('Absolute Impact', ascending=False)
                    
                    # --- FIX for use_container_width ---
                    st.dataframe(importance_df.head(10), width='stretch')
                    
                except Exception as e:
                    st.warning(f"Could not compute SHAP values: {str(e)}")
            
            # Visualization
            st.markdown("---")
            st.subheader("📊 Feature Importance Visualization")
            
            try:
                fig, ax = plt.subplots(figsize=(10, 6))
                importance_df_top = importance_df.head(10)
                colors = ['#FF4B4B' if x < 0 else '#4BFF4B' for x in importance_df_top['SHAP Value']]
                ax.barh(importance_df_top['Feature'], importance_df_top['SHAP Value'], color=colors, alpha=0.7)
                ax.set_xlabel('SHAP Value (Impact on Prediction)', fontsize=12)
                ax.set_ylabel('Features', fontsize=12)
                ax.set_title(f'Top 10 Feature Importance for {selected_disease}', fontsize=14, fontweight='bold')
                ax.axvline(x=0, color='grey', linestyle='--', linewidth=1)
                plt.tight_layout()
                # --- FIX for use_container_width ---
                st.pyplot(fig, width='stretch')
                plt.close(fig) 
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
                # --- FIX for use_container_width ---
                st.pyplot(fig, width='stretch')
                plt.close(fig) 
                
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
    **Model:** {type(model).__name__}
    **Path:** `{MODEL_PATHS[selected_disease]}`
    """)

with col_info2:
    st.markdown("""
    **Instructions:**
    1. Select a disease from the sidebar.
    2. Upload a PDF report (optional).
    3. Review AI-filled data.
    4. Click 'Predict'.
    5. View prediction and SHAP explanations.
    
    **SHAP Plot Colors:**
    * **Green:** Pushes prediction higher.
    * **Red:** Pushes prediction lower.
    """)

with st.expander("📋 View All Features (Exact Names)"):
    feature_df = pd.DataFrame({
        'Feature Name': features,
        'Index': range(len(features))
    })
    # --- FIX for use_container_width ---
    st.dataframe(feature_df, width='stretch')

st.markdown("---")
st.caption("Multi-Disease Prediction System | Streamlit + SHAP + scikit-learn + Google Gemini")