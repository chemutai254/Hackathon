import sys
import streamlit as st
import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import OrdinalEncoder


try:
    import sklearn._loss._loss as _sklearn_loss_cy
    sys.modules.setdefault('_loss', _sklearn_loss_cy)
except Exception:
    pass   

st.markdown("""
<style>
    .stApp {
        background-color: #1b5e20;
    }
    
    /* Dropdown → white bg, black text */
    .stSelectbox div[data-baseweb="select"] > div:first-child {
        background-color: white !important;
        color: black !important;
        border-color: #ccc !important;
    }

    .stSelectbox div[data-baseweb="select"] > div:first-child * {
        color: black !important;
    }

    .stSelectbox div[data-baseweb="select"] svg {
        fill: black !important;
    }

    ul[data-testid="stVirtualDropdown"] {
        background-color: white !important;
    }

    ul[data-testid="stVirtualDropdown"] li {
        color: black !important;
    }

    ul[data-testid="stVirtualDropdown"] li[aria-selected="true"] {
        background-color: #e8f5e9 !important;
    }

    ul[data-testid="stVirtualDropdown"] li:hover {
        background-color: #c8e6c9 !important;
    }

    /* Number inputs → white bg, black text */
    [data-testid="stNumberInput"] input {
        background-color: white !important;
        color: black !important;
        border-color: #ccc !important;
    }

    [data-testid="stNumberInput"] input::placeholder {
        color: #666 !important;
    }

    /* Slider track/label */
    [data-testid="stSlider"] label {
        color: white !important;
    }

    /* Buttons → white bg, black text */
    stButton > button,
    [data-testid="stButton"] button {
        background-color: white !important;
        color: black !important;
        border: 1px solid #ccc !important;
    }

    stButton > button:hover,
    [data-testid="stButton"] button:hover {
        background-color: #e8f5e9 !important;
        color: black !important;
        border-color: #999 !important;
    }

    /* Labels → white (readable on green bg) */
    [data-testid="stWidgetLabel"] p {
        color: white !important;
    }

    /* Subheaders and body text */
    h1, h2, h3, h4 {
        color: white !important;
    }

    p, .stText {
        color: white !important;
    }

    /* Metric value */
    [data-testid="stMetricValue"] {
        color: white !important;
    }

    /* Info/success/warning/error boxes keep their own bg */
    [data-testid="stStatusWidget"] {
        background-color: white !important;
        color: black !important;
    } 
    
         /* Buttons — eliminate all black */
    [data-testid="stButton"] button,
    [data-testid="stButton"] button *,
    [data-testid="stButton"] button span {
        background-color: white !important;
        color: black !important;
        border: none !important;
        box-shadow: none !important;
    }

    [data-testid="stButton"] button:hover,
    [data-testid="stButton"] button:hover * {
        background-color: #e8f5e9 !important;
        color: black !important;
        border: none !important;
        box-shadow: none !important;
    }

    /* Remove the outer wrapper background */
    [data-testid="stButton"] {
        background-color: transparent !important;
    }   

    /* Selectbox control and its dropdown menu → white bg, black text */
    div[data-baseweb="select"] > div {
        background-color: white !important;
        border-color: #ccc !important;
    }
    div[data-baseweb="select"] *,
    div[data-baseweb="popover"] * {
        color: black !important;
        fill: black !important;
    }
    div[data-baseweb="popover"] ul,
    div[data-baseweb="popover"] li {
        background-color: white !important;
    }
    /* Theme text is white; force typed/selected values black on the white inputs */
    [data-testid="stNumberInput"] input,
    [data-testid="stNumberInput"] button {
        color: black !important;
        -webkit-text-fill-color: black !important;
        background-color: white !important;
    }
    div[data-baseweb="select"] * {
        -webkit-text-fill-color: black !important;
    }
    /* The select's search input overlays the selected value; keep it see-through */
    div[data-baseweb="select"] input {
        background-color: transparent !important;
    }
    div[data-baseweb="popover"] li:hover,
    div[data-baseweb="popover"] li[aria-selected="true"] {
        background-color: #e8f5e9 !important;
    }
</style>
""", unsafe_allow_html=True)   

st.set_page_config(page_title="Global Health System Capacity & Strain Predictor", layout="wide")
st.title("🏥 Global Health System Capacity Strain & Archetype Explorer")
st.write("Predict elective surgery wait times (Supervised) and classify health system archetypes (Unsupervised).")

# Load saved models
@st.cache_resource
def load_models():
    kmeans_model = joblib.load('kmeans_health_clusters.pkl')
    rf_model = joblib.load('best_model_supervised.pkl')
    return kmeans_model, rf_model

kmeans_model, rf_model = load_models()

tab1, tab2 = st.tabs(["📈 Predict Elective Wait Time (Supervised)", "🧩 Classify System Archetype (Unsupervised)"])

# --- tab1: Supervised Prediction ---
with tab1:
    st.subheader("Simulate Capacity & Workforce Conditions")
    col1, col2, col3 = st.columns(3)

    with col1:
        beds = st.slider("Hospital Beds per 1,000", 0.2, 15.0, 3.0)
        doctors = st.slider("Doctors per 1,000", 0.1, 6.5, 3.2)
        nurses = st.slider("Nurses per 1,000", 0.5, 22.0, 9.5)
        spend = st.number_input("Health Spend per Capita (USD)", 20, 15000, 5000)

    with col2:
        vacancy = st.slider("Staff Vacancy Rate (%)", 2.0, 26.0, 8.5)
        burnout = st.slider("Workforce Burnout Index", 45.0, 90.0, 65.0)
        intl_recruit = st.slider("International Recruitment (%)", 0.0, 55.0, 12.0)
        pandemic_phase = st.selectbox("Pandemic Phase", ["Pre-Pandemic", "Acute Pandemic", "Recovery", "Post-Pandemic"])

    with col3:
        healthcare_model = st.selectbox("Healthcare Model", ["Beveridge", "Bismarck", "National Health Insurance", "Out-of-Pocket Led", "Private Insurance Led"])
        income_group = st.selectbox("Income Group", ["High income", "Upper middle income", "Lower middle income", "Low income"])
        who_region = st.selectbox("WHO Region", ["European Region", "African Region", "Western Pacific Region", "Region of the Americas", "South-East Asia Region", "Eastern Mediterranean Region"])
        area_type = st.selectbox("Area Type", ["Metropolitan", "Urban", "Mixed", "Rural"])

    # Build single-row DataFrame matching training schema
    input_data = pd.DataFrame([{
        'beds_per_1000': beds,
        'cardiovascular_prevalence_pct': 9.0,
        'diabetes_prevalence_pct': 7.3,
        'cancer_incidence_per_100k': 545.0,
        'respiratory_illness_pct': 9.4,
        'health_spend_per_capita_usd': spend,
        'area_type': area_type,
        'population_thousands': 5000,
        'hospitals_count': 112,
        'who_region': who_region,
        'income_group': income_group,
        'is_oecd_member': 1 if income_group == "High income" else 0,
        'is_eu_member': 1 if who_region == "European Region" else 0,
        'healthcare_model': healthcare_model,
        'population_millions': 55.0,
        'year': 2024,
        'quarter': 4,
        'pandemic_phase': pandemic_phase,
        'is_acute_pandemic': 1 if pandemic_phase == "Acute Pandemic" else 0,
        'doctors_per_1000': doctors,
        'nurses_per_1000': nurses,
        'vacancy_rate_pct': vacancy,
        'burnout_index': burnout,
        'international_recruit_pct': intl_recruit
    }])
      
    # Define the categorical columns and their categories 
    categorical_cols = ['area_type', 'who_region', 'income_group', 'healthcare_model', 'pandemic_phase']

    categories = {
        'area_type': ['Metropolitan', 'Urban', 'Mixed', 'Rural'],
        'who_region': ['European Region', 'African Region', 'Western Pacific Region',
                    'Region of the Americas', 'South-East Asia Region', 'Eastern Mediterranean Region'],
        'income_group': ['High income', 'Upper middle income', 'Lower middle income', 'Low income'],
        'healthcare_model': ['Beveridge', 'Bismarck', 'National Health Insurance',
                            'Out-of-Pocket Led', 'Private Insurance Led'],
        'pandemic_phase': ['Pre-Pandemic', 'Acute Pandemic', 'Recovery', 'Post-Pandemic']
    }

    # Encode the inputs
    input_data[categorical_cols] = input_data[categorical_cols].apply(
        lambda col: col.map({v: i for i, v in enumerate(categories[col.name])})
    )   

    if st.button("Predict Wait Time"):
        # input_data = input_data[rf_model.feature_names_in_]
        pred_weeks = rf_model.predict(input_data)[0]
        st.metric(label="Predicted Elective Surgery Wait Time", value=f"{pred_weeks:.1f} Weeks")
        if pred_weeks > 15:
            st.error("High Capacity Strain Warning: Elective wait times exceed 15 weeks.")
        elif pred_weeks > 10:
            st.warning("Moderate Strain: Wait times are above pre-pandemic norms.")
        else:
            st.success("Healthy Capacity: Wait times are well controlled.")

# --- tab2: Unsupervised - KMeans Clustering ---
with tab2:
    st.subheader("Identify Global Health System Operational Archetype")
    c1, c2 = st.columns(2)
    with c1:
        c_beds = st.number_input("Beds per 1,000", 0.2, 15.0, 3.5, key="c_beds")
        c_icu = st.number_input("ICU Occupancy (%)", 40.0, 98.0, 75.0)
        c_ed = st.number_input("ED 4-Hour Target Met (%)", 30.0, 95.0, 76.0)
        c_wait = st.number_input("Elective Wait (Weeks)", 4.0, 45.0, 11.5)
        c_los = st.number_input("Avg Length of Stay (Days)", 3.0, 22.0, 6.8)
        c_readm = st.number_input("30-Day Readmission (%)", 7.0, 22.0, 13.2)
    with c2:
        c_ex_mort = st.number_input("Excess Mortality per 100k", -15.0, 100.0, 10.0)
        c_mort = st.number_input("Mortality per 1,000", 4.0, 15.0, 8.8)
        c_spend = st.number_input("Spend per Capita (USD)", 20, 15000, 6000, key="c_spend")
        c_doc = st.number_input("Doctors per 1,000", 0.1, 6.5, 3.8, key="c_doc")
        c_nurse = st.number_input("Nurses per 1,000", 0.5, 22.0, 11.0, key="c_nurse")
        c_vac = st.number_input("Vacancy Rate (%)", 2.0, 26.0, 8.0, key="c_vac")
        c_burn = st.number_input("Burnout Index", 45.0, 90.0, 65.0, key="c_burn")

    cluster_input = pd.DataFrame([{
        'beds_per_1000': c_beds, 'icu_occupancy_pct': c_icu, 'ed_4hr_pct': c_ed,
        'elective_wait_weeks': c_wait, 'avg_length_of_stay_days': c_los,
        'readmission_30d_pct': c_readm, 'excess_mortality_per_100k': c_ex_mort,
        'mortality_per_1000': c_mort, 'health_spend_per_capita_usd': c_spend,
        'doctors_per_1000': c_doc, 'nurses_per_1000': c_nurse,
        'vacancy_rate_pct': c_vac, 'burnout_index': c_burn
    }])
        
    cluster_labels = {
        0: "Cluster 0: Resource-Constrained & High-Backlog System (Low spend/staffing, high vacancy & wait times)",
        1: "Cluster 1: High-Spend, High-Throughput System (Strong staffing, shorter stays, high ICU utilization)",
        2: "Cluster 2: High-Bed-Capacity / Long-Stay System (Very high bed density & extended inpatient stays)"
    }

    if st.button("Assign Operational Cluster"):
        cluster_input = cluster_input[kmeans_model.feature_names_in_]
        cluster_id = kmeans_model.predict(cluster_input)[0]
        st.info(f"**Assigned Archetype:** {cluster_labels[cluster_id]}")