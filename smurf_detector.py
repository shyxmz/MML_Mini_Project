import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- 1. UI Configuration & Styling ---
st.set_page_config(
    page_title="Smurf Detection Engine", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for slight UI tweaks (optional, but makes it look cleaner)
st.markdown("""
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    </style>
""", unsafe_allow_html=True)

st.title("Anti-Smurf Detection Engine")
st.markdown("Analyze player accounts using theoretical probability models and historical machine learning data.")
st.markdown("Name: Modi Shyam Navinkumar | Roll No: S20230010147 | MML Mini Project")
st.divider()

# --- 2. Data & Model Caching (Backend Logic) ---
@st.cache_data 
def load_historical_data():
    np.random.seed(42)
    # Legit beginners
    legit_kd = np.random.normal(0.8, 0.3, 800)
    legit_hs = np.random.normal(15, 5, 800)
    legit_win = np.random.normal(45, 10, 800)
    legit_labels = np.zeros(800)
    
    # Smurfs
    smurf_kd = np.random.normal(3.5, 0.8, 200)
    smurf_hs = np.random.normal(40, 10, 200)
    smurf_win = np.random.normal(75, 10, 200)
    smurf_labels = np.ones(200)
    
    data = pd.DataFrame({
        'Kill_Death_Ratio': np.concatenate([legit_kd, smurf_kd]),
        'Headshot_Percentage': np.concatenate([legit_hs, smurf_hs]),
        'Win_Rate': np.concatenate([legit_win, smurf_win]),
        'Is_Smurf': np.concatenate([legit_labels, smurf_labels])
    })
    
    data['Kill_Death_Ratio'] = data['Kill_Death_Ratio'].clip(lower=0.1)
    data['Headshot_Percentage'] = data['Headshot_Percentage'].clip(0, 100)
    data['Win_Rate'] = data['Win_Rate'].clip(0, 100)
    return data

@st.cache_resource
def train_model(df):
    X = df[['Kill_Death_Ratio', 'Headshot_Percentage', 'Win_Rate']]
    y = df['Is_Smurf']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, acc

df = load_historical_data()
model, accuracy = train_model(df)


# --- 3. Frontend Layout ---
tab1, tab2 = st.tabs(["Bayesian Inference Engine", "ML Prediction Engine"])

# ==========================================
# TAB 1: BAYESIAN INFERENCE
# ==========================================
with tab1:
    st.subheader("Single-Match Belief Updater")
    st.markdown("Update confidence levels after observing an anomalous match performance.")
    
    col_params, col_results = st.columns([1, 1.5], gap="large")
    
    with col_params:
        st.markdown("**Configure Hypotheses**")
        prior = st.slider("Base Smurf Rate P(H)", 0.01, 0.50, 0.10, 0.01, help="Expected % of smurfs in the queue.")
        likelihood_smurf = st.slider("Smurf Hit Rate P(E|H)", 0.10, 0.99, 0.60, 0.01, help="Chance a smurf drops 30+ kills.")
        likelihood_noob = st.slider("False Positive Rate P(E|¬H)", 0.01, 0.20, 0.02, 0.01, help="Chance a legit player gets lucky.")

    with col_results:
        st.markdown("**Live Analysis Results**")
        
        prob_not_smurf = 1 - prior
        prob_evidence = (likelihood_smurf * prior) + (likelihood_noob * prob_not_smurf)
        posterior = (likelihood_smurf * prior) / prob_evidence

        metrics_col1, metrics_col2 = st.columns(2)
        metrics_col1.metric("Initial Suspicion (Prior)", f"{prior * 100:.1f}%")
        metrics_col2.metric("Updated Suspicion (Posterior)", f"{posterior * 100:.1f}%", f"{(posterior - prior) * 100:.1f}% increase")
        
        # Hide the math in an expander to clean up the UI
        with st.expander("View Mathematical Proof (Bayes' Theorem)"):
            st.latex(r"P(H|E) = \frac{P(E|H) \cdot P(H)}{P(E)}")
            st.markdown(f"**Calculated Denominator P(E):** `{prob_evidence:.4f}`")
            st.markdown(f"**Final Computation:** `({likelihood_smurf} * {prior}) / {prob_evidence:.4f} = {posterior:.4f}`")


# ==========================================
# TAB 2: ML PREDICTION
# ==========================================
with tab2:
    st.subheader("Historical Data Classifier")
    st.markdown("Run a suspected account against our Random Forest model trained on historical data.")
    
    # Hide the database overview in an expander
    with st.expander(f"View Training Database (Model Accuracy: {accuracy*100:.1f}%)"):
        st.markdown("Sample of the historical data used to train the classification model:")
        # FIX: using width='stretch' instead of use_container_width=True
        st.dataframe(df.sample(10).style.format("{:.2f}"), width='stretch')

    # Use a Form so the page doesn't refresh until the user is ready
    with st.form("prediction_form"):
        st.markdown("**Input Suspect Player Metrics**")
        col_input1, col_input2, col_input3 = st.columns(3)
        
        with col_input1:
            new_kd = st.number_input("Kill/Death Ratio", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
        with col_input2:
            new_hs = st.number_input("Headshot Percentage (%)", min_value=0, max_value=100, value=20, step=1)
        with col_input3:
            new_win = st.number_input("Account Win Rate (%)", min_value=0, max_value=100, value=50, step=1)
            
        submitted = st.form_submit_button("Run Classification Analysis", type="primary")

    if submitted:
        input_data = pd.DataFrame([[new_kd, new_hs, new_win]], columns=['Kill_Death_Ratio', 'Headshot_Percentage', 'Win_Rate'])
        prediction = model.predict(input_data)[0]
        confidence = model.predict_proba(input_data)[0][int(prediction)]
        
        if prediction == 1:
            st.error(f"**Flagged as Smurf Account** — Machine Learning Confidence: **{confidence*100:.1f}%**")
        else:
            st.success(f"**Verified Legitimate Player** — Machine Learning Confidence: **{confidence*100:.1f}%**")