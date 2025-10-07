import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import pickle
import os

# --------------------------
# PAGE CONFIG
# --------------------------
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="💓",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# --------------------------
# LOAD DATA & CALCULATE AVERAGES
# --------------------------
@st.cache_data
def load_data():
    """Loads the heart disease dataset and prepares it for visualization."""
    try:
        df_viz = pd.read_csv("heart.csv", sep=';')
        # Convert age from days to years for display and comparison
        df_viz['age'] = (df_viz['age'] / 365).round().astype(int)
        
        # Calculate average values for the comparison chart
        averages = df_viz.groupby('cardio').mean()
        return df_viz, averages
    except FileNotFoundError:
        st.error("❌ The file 'heart.csv' was not found. Please make sure it's in the same folder as the app.")
        st.stop()
    except Exception as e:
        st.error(f"An error occurred while loading the data: {e}")
        st.stop()

df_for_viz, feature_averages = load_data()
TARGET_COLUMN = 'cardio'

# --------------------------
# MODEL TRAINING
# --------------------------
def train_model():
    """Trains a RandomForestClassifier and saves it with a scaler."""
    # Use the original data with age in days for training
    df_train = pd.read_csv("heart.csv", sep=';')
    
    X = df_train.drop(TARGET_COLUMN, axis=1)
    y = df_train[TARGET_COLUMN]

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    scaler.fit(X_train) # Fit the scaler

    X_train_scaled = scaler.transform(X_train)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    with open("model.pkl", "wb") as f:
        pickle.dump((model, scaler), f)
    
    return model, scaler

# Load or train model
if os.path.exists("model.pkl"):
    with open("model.pkl", "rb") as f:
        model, scaler = pickle.load(f)
else:
    st.info("Model not found, training a new one...")
    model, scaler = train_model()
    st.success("Model training complete.")


# --------------------------
# SESSION STATE & NAVIGATION
# --------------------------
if 'page' not in st.session_state:
    st.session_state.page = 'input'
if 'user_input_for_viz' not in st.session_state:
    st.session_state.user_input_for_viz = {}
if 'prediction_result' not in st.session_state:
    st.session_state.prediction_result = None

def go_to_results():
    st.session_state.page = 'results'

def go_to_input():
    st.session_state.page = 'input'

# --------------------------
# MAIN APP LOGIC
# --------------------------

# --- INPUT PAGE ---
if st.session_state.page == 'input':
    st.title("❤️ Heart Disease Prediction")
    st.markdown("Please enter your details below. The model will predict your risk of heart disease.")

    with st.form("input_form"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age (years)", min_value=1, max_value=100, value=50)
            gender_option = st.selectbox("Gender", options=["Male", "Female"])
            height = st.number_input("Height (cm)", min_value=50, max_value=250, value=170)
            weight = st.number_input("Weight (kg)", min_value=10.0, max_value=300.0, value=70.0, step=0.5)

        with col2:
            ap_hi = st.slider("Systolic Blood Pressure (ap_hi)", 50, 250, 120)
            ap_lo = st.slider("Diastolic Blood Pressure (ap_lo)", 30, 200, 80)
            cholesterol_option = st.selectbox("Cholesterol", options=["1 - Normal", "2 - Above Normal", "3 - Well Above Normal"])
            gluc_option = st.selectbox("Glucose", options=["1 - Normal", "2 - Above Normal", "3 - Well Above Normal"])

        smoke = st.radio("Do you smoke?", options=["No", "Yes"], horizontal=True)
        alco = st.radio("Do you consume alcohol?", options=["No", "Yes"], horizontal=True)
        active = st.radio("Are you physically active?", options=["No", "Yes"], horizontal=True)

        submitted = st.form_submit_button("Predict My Heart Disease Risk")

        if submitted:
            gender_val = 2 if gender_option == "Male" else 1
            cholesterol_val = int(cholesterol_option.split(' ')[0])
            gluc_val = int(gluc_option.split(' ')[0])
            smoke_val = 1 if smoke == "Yes" else 0
            alco_val = 1 if alco == "Yes" else 0
            active_val = 1 if active == "Yes" else 0

            # Store user input for the model (with age in days)
            user_input_model = {
                'id': 0, # Dummy ID, as model expects it
                'age': age * 365, # Convert back to days for the model
                'gender': gender_val,
                'height': height,
                'weight': weight,
                'ap_hi': ap_hi,
                'ap_lo': ap_lo,
                'cholesterol': cholesterol_val,
                'gluc': gluc_val,
                'smoke': smoke_val,
                'alco': alco_val,
                'active': active_val
            }
            # Store user input for visualizations (with age in years)
            st.session_state.user_input_for_viz = user_input_model.copy()
            st.session_state.user_input_for_viz['age'] = age

            input_df = pd.DataFrame([user_input_model])
            
            # FIX: Ensure columns are in the same order as when the model was trained
            input_df = input_df[scaler.feature_names_in_]

            scaled_input = scaler.transform(input_df)
            prediction = model.predict(scaled_input)[0]
            probability = model.predict_proba(scaled_input)[0][1]

            st.session_state.prediction_result = (prediction, probability)
            go_to_results()
            st.rerun()

# --- RESULTS PAGE ---
elif st.session_state.page == 'results':
    st.title("🩺 Prediction Results")
    
    prediction, probability = st.session_state.prediction_result
    prob_percent = probability * 100

    # --- Clear Prediction Text ---
    st.markdown("### Your Result")
    if prediction == 1:
        st.error(f"The model predicts a **High Chance** that you have heart disease.", icon="💔")
        st.write(f"The predicted percentage that you **have** heart disease is **{prob_percent:.2f}%**.")
        st.info(f"This means the predicted percentage that you **do not have** heart disease is **{100-prob_percent:.2f}%**.", icon="ℹ️")
    else:
        st.success(f"The model predicts a **Low Chance** that you have heart disease.", icon="❤️")
        st.write(f"The predicted percentage that you **have** heart disease is **{prob_percent:.2f}%**.")
        st.info(f"This means the predicted percentage that you **do not have** heart disease is **{100-prob_percent:.2f}%**.", icon="ℹ️")

    st.markdown("---")
    st.subheader("📊 Result Visualizations")

    # --- Visualization 1: Risk Gauge ---
    fig_gauge, ax_gauge = plt.subplots(figsize=(6, 3))
    ax_gauge.barh([0], [prob_percent], color='red' if prediction == 1 else 'green', height=0.5)
    ax_gauge.barh([0], [100], color='lightgray', alpha=0.5, left=0, height=0.5)
    ax_gauge.set_xlim(0, 100)
    ax_gauge.text(prob_percent, 0, f" {prob_percent:.1f}%", va='center', ha='left' if prob_percent < 90 else 'right', color='white' if prob_percent > 10 else 'black', fontweight='bold')
    ax_gauge.set_yticks([])
    ax_gauge.set_xticks([0, 25, 50, 75, 100])
    ax_gauge.set_title("Risk of Having Heart Disease", fontweight='bold')
    ax_gauge.spines['top'].set_visible(False)
    ax_gauge.spines['right'].set_visible(False)
    ax_gauge.spines['bottom'].set_visible(True)
    ax_gauge.spines['left'].set_visible(False)
    st.pyplot(fig_gauge)

    # --- Visualization 2: Feature Comparison ---
    st.markdown("### How Your Health Metrics Compare")
    st.write("This chart compares your key health metrics to the average values for people with and without heart disease in the dataset.")
    
    features_to_compare = {
        'age': 'Age (Years)', 'weight': 'Weight (kg)', 'ap_hi': 'Systolic BP',
        'ap_lo': 'Diastolic BP', 'cholesterol': 'Cholesterol'
    }
    
    user_values = {key: st.session_state.user_input_for_viz[key] for key in features_to_compare}
    low_risk_avg = {key: feature_averages.loc[0, key] for key in features_to_compare}
    high_risk_avg = {key: feature_averages.loc[1, key] for key in features_to_compare}

    labels = list(features_to_compare.values())
    user_data = list(user_values.values())
    low_risk_data = list(low_risk_avg.values())
    high_risk_data = list(high_risk_avg.values())

    x = np.arange(len(labels))
    width = 0.25

    fig_comp, ax_comp = plt.subplots(figsize=(12, 7))
    rects1 = ax_comp.bar(x - width, user_data, width, label='Your Values', color='orange')
    rects2 = ax_comp.bar(x, low_risk_data, width, label='Avg. (Low Risk)', color='green')
    rects3 = ax_comp.bar(x + width, high_risk_data, width, label='Avg. (High Risk)', color='red')
    
    ax_comp.set_ylabel('Values')
    ax_comp.set_title('Comparison of Your Metrics to Population Averages')
    ax_comp.set_xticks(x)
    ax_comp.set_xticklabels(labels, rotation=15, ha="right")
    ax_comp.legend()
    ax_comp.bar_label(rects1, padding=3, fmt='%.0f')
    ax_comp.bar_label(rects2, padding=3, fmt='%.0f')
    ax_comp.bar_label(rects3, padding=3, fmt='%.0f')

    fig_comp.tight_layout()
    st.pyplot(fig_comp)

    st.button("Make Another Prediction", on_click=go_to_input)

