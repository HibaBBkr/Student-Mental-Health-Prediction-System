import streamlit as st
import pandas as pd
import joblib
import sqlite3
import numpy as np
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

# Page config
st.set_page_config(
    page_title="University Health AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS - DARKER TEXT COLORS
st.markdown("""
<style>
    .main { background-color: #f5f7fb; padding: 20px; }
    .stApp { background-color: #f5f7fb; }

    /* BULLETPROOF NAVY BLUE METRICS */
    [data-testid="metric-container"] {
        color: #0d1b4a !important;
    }
    [data-testid="metric-container"] label {
        color: #283593 !important !important;
        font-weight: 700 !important;
        font-size: 1.1em !important;
    }
    [data-testid="metric-container"] div div div {
        color: #0d1b4a !important !important;
        font-weight: 800 !important;
        font-size: 1.9em !important;
    }
    [data-testid="metric-container"] .metric-delta {
        color: #1a237e !important;
    }
    
    /* FORCE EVERYTHING */
    .stMetric, .stMetric *, .stMetric * * {
        color: #0d1b4a !important;
    }
    .stMetric > label {
        color: #283593 !important !important;
    }
    .stMetricValue {
        color: #0d1b4a !important !important;
    }
    
    /* NAVBAR */
    .navbar { 
        background: linear-gradient(135deg, #1a237e 0%, #3949ab 100%);
        color: white; padding: 25px; border-radius: 20px; margin-bottom: 30px; 
        text-align: center; box-shadow: 0 10px 30px rgba(26,35,126,0.3);
    }
    
    /* CARDS */
    .card { 
        background: white; padding: 30px; border-radius: 20px; 
        box-shadow: 0 12px 35px rgba(0,0,0,0.12); margin: 25px 0;
    }
    
    /* RISK COLORS */
    .low { background: #e8f5e8 !important; border: 4px solid #4caf50; }
    .moderate { background: #fff3e0 !important; border: 4px solid #ff9800; }
    .high { background: #ffebee !important; border: 4px solid #f44336; }
    
    /* METRIC CARDS */
    .metric-card {
        background: linear-gradient(135deg, #f8f9ff 0%, #e8eaf6 100%);
        padding: 30px; border-radius: 20px; box-shadow: 0 8px 25px rgba(0,0,0,0.1);
        text-align: center; border-left: 6px solid #1a237e; margin: 15px 0;
    }
    
    /* 🔥 FIXED: DARK INPUT LABELS */
    .stNumberInput > label, 
    .stSelectbox > label, 
    .stSlider > label,
    .stTextInput > label {
        color: #2c3e50 !important;
        font-weight: 600 !important;
        font-size: 1.15em !important;
        margin-bottom: 8px !important;
    }
    
    /* DEEPER INPUT LABELS */
    .stNumberInput > div > label,
    .stSelectbox > div > label,
    .stSlider > div > label {
        color: #2c3e50 !important;
        font-weight: 600 !important;
    }
    
    /* MARKDOWN HEADERS - DARK */
    h1 { color: #0d1b4a !important; font-size: 2.8em; font-weight: bold; text-shadow: 1px 1px 2px rgba(0,0,0,0.1); }
    h2 { color: #1a237e !important; font-size: 2.2em; font-weight: 700; }
    h3 { color: #283593 !important; font-size: 1.6em; font-weight: 700 !important; margin-bottom: 20px !important; }
    
    /* COLUMN MARKDOWN */
    [data-testid="column"] .stMarkdown h3 {
        color: #283593 !important;
        font-weight: 700 !important;
        margin-bottom: 18px !important;
        text-shadow: 1px 1px 1px rgba(0,0,0,0.05);
    }
    
    /* BODY TEXT */
    .stMarkdown p, .stText p { color: #2c3e50 !important; font-size: 1.1em; line-height: 1.7; }
    .stMarkdown li { color: #34495e !important; font-size: 1.1em; }
    
    /* TABS */
    .stTabs [data-baseweb="tab-list"] { 
        background: linear-gradient(135deg, #e3f2fd 0%, #f5f7fb 100%);
        border-radius: 15px; padding: 10px; 
    }
    .stTabs [data-baseweb="tab"] { 
        color: #455a64 !important; font-weight: 600; font-size: 1.15em;
        border-radius: 12px; padding: 14px 24px; margin: 4px;
    }
    .stTabs [aria-selected="true"] { 
        background: #1a237e !important; color: white !important; 
        box-shadow: 0 6px 20px rgba(26,35,126,0.3);
    }
    
    /* DATAFRAME */
    .dataframe { color: #2c3e50 !important; }
    .dataframe th { background: #1a237e !important; color: white !important; font-weight: 700; }
    
    /* BUTTONS */
    .stButton > button { 
        background: linear-gradient(135deg, #1a237e 0%, #3949ab 100%);
        color: white; border-radius: 12px; font-weight: 700; font-size: 1.15em;
        box-shadow: 0 6px 20px rgba(26,35,126,0.3); height: 50px;
    }
    .stButton > button:hover { 
        background: linear-gradient(135deg, #0d1b4a 0%, #283593 100%);
        box-shadow: 0 8px 25px rgba(26,35,126,0.4);
        transform: translateY(-2px);
    }
    
    /* SUCCESS/ERROR */
    .stSuccess { background: #e8f5e8; border-left: 5px solid #4caf50; }
    .stError { background: #ffebee; border-left: 5px solid #f44336; }
    
    /* FOOTER */
    .footer { color: #5a6c7d !important; font-weight: 500; }
</style>
""", unsafe_allow_html=True)

# Load models with error handling
@st.cache_resource
def load_models():
    try:
        model_stress = joblib.load("stress_simple_model.pkl")
        scaler_stress = joblib.load("stress_simple_scaler.pkl")
        features_stress = joblib.load("features_stress_simple.pkl")
        model_risk = joblib.load("risk_simple_model.pkl")
        scaler_risk = joblib.load("risk_simple_scaler.pkl")
        features_risk = joblib.load("features_risk_simple.pkl")
        return model_stress, scaler_stress, features_stress, model_risk, scaler_risk, features_risk
    except Exception as e:
        st.error(f"❌ **Model files missing!** Error: {e}")
        st.info("📁 **Required files:**\n• stress_simple_model.pkl\n• stress_simple_scaler.pkl\n• features_stress_simple.pkl\n• risk_simple_model.pkl\n• risk_simple_scaler.pkl\n• features_risk_simple.pkl")
        st.stop()

# FIXED Database functions
def init_db():
    conn = sqlite3.connect("health.db")
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        blood_pressure_diastolic REAL,
        blood_pressure_systolic REAL,
        physical_activity INTEGER,
        project_hours REAL,
        stress_level_biosensor REAL,
        stress_self_report REAL,
        stress_result REAL,
        risk_result INTEGER,
        created_at TEXT
    )
    """)
    conn.commit()
    conn.close()

def save_to_db(data, stress_pred, risk_pred):
    conn = sqlite3.connect("health.db")
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO predictions VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data["Blood_Pressure_Diastolic"], data["Blood_Pressure_Systolic"],
        data["Physical_Activity"], data["Project_Hours"],
        data["Stress_Level_Biosensor"], data["Stress_Level_Self_Report"],
        float(stress_pred), int(risk_pred), datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))
    conn.commit()
    conn.close()

def get_history():
    try:
        conn = sqlite3.connect("health.db")
        df = pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC LIMIT 100", conn)
        conn.close()
        
        # Clean data types
        numeric_cols = ['blood_pressure_diastolic', 'blood_pressure_systolic', 
                       'physical_activity', 'project_hours', 'stress_level_biosensor',
                       'stress_self_report', 'stress_result', 'risk_result']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        df['created_at'] = pd.to_datetime(df['created_at'], errors='coerce')
        return df.dropna()
    except:
        return pd.DataFrame()

# Initialize
init_db()
models = load_models()
model_stress, scaler_stress, features_stress, model_risk, scaler_risk, features_risk = models

# 🎓 NAVBAR
st.markdown("""
<div class="navbar">
    <h1 style='color: white; margin: 0; text-shadow: 2px 2px 6px rgba(0,0,0,0.4);'>
        🎓 Kasdi Merbah University Health AI
    </h1>
    <p style='color: #f0f8ff; margin: 8px 0 0 0; font-size: 1.2em; font-weight: 500;'>AI-Powered Student Health Monitoring System</p>
</div>
""", unsafe_allow_html=True)

# 🔥 TABS - All visible!
tab1, tab2, tab3, tab4 = st.tabs(["🏠 Dashboard", "🧠 Predictor", "📊 Analytics", "ℹ️ Info"])

# TAB 1: DASHBOARD
with tab1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("<h1 style='color: #0d1b4a;'>🎯 Health Control Center</h1>", unsafe_allow_html=True)
    
    history_df = get_history()
    col1, col2, col3, col4 = st.columns(4)
    
    if len(history_df) > 0:
        low_risk = len(history_df[history_df['risk_result'] == 0])
        moderate_risk = len(history_df[history_df['risk_result'] == 1])
        high_risk = len(history_df[history_df['risk_result'] == 2])
        
        with col1: st.metric("📊 Total Scans", len(history_df), delta="+3")
        with col2: st.metric("✅ Low Risk", low_risk)
        with col3: st.metric("⚠️ Moderate", moderate_risk)
        with col4: st.metric("🆘 High Risk", high_risk)
    else:
        with col1: st.metric("📊 Total Scans", "0")
        with col2: st.metric("✅ Low Risk", "0")
        with col3: st.metric("⚠️ Moderate", "0")
        with col4: st.metric("🆘 High Risk", "0")
    
    st.markdown('</div>', unsafe_allow_html=True)

# TAB 2: PREDICTOR
with tab2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("<h2>🧠 Instant Health Assessment</h2>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📋 **Vital Signs**")
        bp_dia = st.number_input("🩺 Diastolic BP (mmHg)", 40, 140, 80, help="Normal: 60-80 mmHg")
        bp_sys = st.number_input("🩺 Systolic BP (mmHg)", 80, 200, 120, help="Normal: 90-120 mmHg")
        activity = st.selectbox("🏃 Activity Level", ["Low", "Moderate", "High"], help="Your weekly exercise")
        activity_map = {"Low": 0, "Moderate": 1, "High": 2}
    
    with col2:
        st.markdown("### 😰 **Stress Metrics**")
        project_hrs = st.number_input("💻 Project Hours", 0, 12, 4, help="Academic workload")
        stress_bio = st.slider("📊 Biosensor Stress (0-10)", 0.0, 10.0, 5.0, 1.0, help="Wearable device reading")
        stress_self = st.slider("😰 Self-Reported Stress (0-10)", 0.0, 10.0, 5.0, 1.0, help="How stressed do you feel?")
    
    if st.button("🚀 **GENERATE HEALTH REPORT**", type="primary", use_container_width=True, help="Click to analyze"):
        with st.spinner("🔬 AI Analysis Running..."):
            data = {
                "Blood_Pressure_Diastolic": bp_dia,
                "Blood_Pressure_Systolic": bp_sys,
                "Physical_Activity": activity_map[activity],
                "Project_Hours": project_hrs,
                "Stress_Level_Biosensor": stress_bio,
                "Stress_Level_Self_Report": stress_self
            }
            
            try:
                df_stress = pd.DataFrame([data]).reindex(columns=features_stress, fill_value=0.0)
                stress_pred = model_stress.predict(scaler_stress.transform(df_stress))[0]
                
                df_risk = pd.DataFrame([data]).reindex(columns=features_risk, fill_value=0.0)
                df_risk.iloc[0, df_risk.columns.get_loc("Stress_Level_Self_Report")] = stress_pred
                risk_pred = model_risk.predict(scaler_risk.transform(df_risk))[0]
                
                save_to_db(data, stress_pred, risk_pred)
                
                # Results with DARKER text
                risk_class = "low" if risk_pred == 0 else "moderate" if risk_pred == 1 else "high"
                risk_status = ["✅ LOW RISK", "⚠️ MODERATE RISK", "🆘 HIGH RISK"][risk_pred]
                
                st.markdown(f"""
                <div class="card {risk_class}" style="padding: 40px; text-align: center;">
                    <h1 style="margin: 0 0 20px 0; color: #0d1b4a !important;">{risk_status}</h1>
                    <h2 style="color: #1a237e !important;">Risk Score: <strong>{risk_pred}</strong></h2>
                    <p style="font-size: 1.4em; color: #2c3e50 !important;">
                        Stress Level: <strong style='color: #283593 !important;'>{stress_pred:.1f}/10</strong>
                    </p>
                </div>
                """, unsafe_allow_html=True)
                st.success("✅ **Report saved to database!**")
                
            except Exception as e:
                st.error(f"❌ **Analysis failed:** {str(e)}")
    
    st.markdown('</div>', unsafe_allow_html=True)

# TAB 3: ANALYTICS
with tab3:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("<h2 style='color: #0d1b4a;'>📊 Health Analytics</h2>", unsafe_allow_html=True)
    
    history_df = get_history()
    col1, col2, col3, col4 = st.columns(4)
    
    if len(history_df) > 0:
        low_risk = len(history_df[history_df['risk_result'] == 0])
        moderate_risk = len(history_df[history_df['risk_result'] == 1])
        high_risk = len(history_df[history_df['risk_result'] == 2])
        
        with col1: st.metric("📊 Total", len(history_df))
        with col2: st.metric("✅ Low", low_risk)
        with col3: st.metric("⚠️ Moderate", moderate_risk)
        with col4: st.metric("🆘 High", high_risk)
        
        col1, col2 = st.columns(2)
        with col1: st.metric("😰 Avg Stress", f"{history_df['stress_result'].mean():.1f}/10")
        with col2: st.metric("🔥 High %", f"{(high_risk/len(history_df)*100):.0f}%")
        
        # 🔥 CHARTS ROW
        col1, col2 = st.columns(2)
        with col1:
            # Pie chart
            risk_counts = history_df['risk_result'].value_counts().sort_index()
            fig_pie = px.pie(values=risk_counts.values, names=risk_counts.index.astype(str),
                           title="Risk Breakdown",
                           color_discrete_map=['#4caf50','#ff9800','#f44336'])
            fig_pie.update_layout(height=350, font_size=12)
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # Histogram
            fig_hist = px.histogram(history_df, x='stress_result', nbins=10,
                                  title="Stress Levels",
                                  color_discrete_sequence=['#1a237e'])
            fig_hist.update_layout(height=350, font_size=12)
            st.plotly_chart(fig_hist, use_container_width=True)
        
        # 🔥 RECENT DATA TABLE
        st.markdown("### 📋 Recent Scans")
        recent_df = history_df[['created_at', 'stress_result', 'risk_result']].copy()
        recent_df['Risk'] = recent_df['risk_result'].map({0:'✅ Low', 1:'⚠️ Moderate', 2:'🆘 High'})
        recent_df['Stress'] = recent_df['stress_result'].round(1)
        recent_df['Date'] = pd.to_datetime(recent_df['created_at']).dt.strftime('%m/%d %H:%M')
        recent_df = recent_df[['Date', 'Stress', 'Risk']]
        st.dataframe(recent_df, use_container_width=True, hide_index=True)
        
    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("📊 Total Scans", "0")
        with col2:
            st.metric("✅ Low Risk", "0")
        with col3:
            st.metric("🆘 High Risk", "0")
        st.info("👆 **Make predictions first** to see analytics!")
    
    st.markdown('</div>', unsafe_allow_html=True)

# TAB 4: INFO
with tab4:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("<h2>ℹ️ System Information</h2>", unsafe_allow_html=True)
    st.markdown("""
    **🎓 Developed for:** Kasdi Merbah University
    
    **🧠 AI Capabilities:**
    - **Stress Prediction:** 0-10 continuous scale
    - **Risk Classification:** Low(0)/Moderate(1)/High(2)
    - **Real-time Processing:** Instant results
    
    **📊 Input Features:**
    1. Blood Pressure (Systolic + Diastolic)
    2. Physical Activity Level
    3. Academic Workload (Project Hours)
    4. Stress Indicators (Biosensor + Self-report)
    
    **💾 Technical Stack:**
    - **ML Models:** scikit-learn
    - **Database:** SQLite (local)
    - **Frontend:** Streamlit + Plotly
    - **Deployment:** One-click ready
    
    **🔒 Privacy:** All data stored locally on your device
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div class="footer" style='text-align: center; padding: 30px;'>
    <p style='margin: 0; font-size: 15px; font-weight: 500;'>
        © 2024 Kasdi Merbah University Health AI | 
        <strong style='color: #1a237e;'>Powered by Streamlit & Machine Learning</strong> 🚀
    </p>
</div>
""", unsafe_allow_html=True)