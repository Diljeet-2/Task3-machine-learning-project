import streamlit as st
import sqlite3
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import os

st.set_page_config(page_title="Teyzix Core | Churn Prediction", page_icon="📡", layout="wide")

# --- Custom CSS for Premium Look ---
st.markdown("""
<style>
    .main-title {
        font-size: 3rem;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #3b82f6, #8b5cf6, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
        padding-bottom: 0px;
    }
    .sub-title {
        font-size: 1.2rem;
        color: #9ca3af;
        margin-top: 5px;
        margin-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255,255,255,0.1);
        padding: 15px 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">TEYZIX CORE Intelli-Base</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Advanced Customer Churn Prediction & Retention Analytics</div>', unsafe_allow_html=True)

@st.cache_data
def load_data():
    if not os.path.exists("data/churn_predictions.db"):
        return pd.DataFrame()
    conn = sqlite3.connect("data/churn_predictions.db")
    df = pd.read_sql("SELECT * FROM weekly_scores", conn)
    conn.close()
    return df

@st.cache_data
def load_metadata():
    try:
        with open("models/metadata.json", "r") as f:
            return json.load(f)
    except:
        return {}
        
df = load_data()
meta = load_metadata()

if df.empty:
    st.warning("No scoring data found. Please run the scoring pipeline (`python src/scoring.py`) first.")
    st.stop()

# --- KPIs ---
latest_date = df['scoring_date'].max()
df_latest = df[df['scoring_date'] == latest_date]

total_customers = len(df_latest)
high_risk = len(df_latest[df_latest['risk_level'] == 'HIGH'])
med_risk = len(df_latest[df_latest['risk_level'] == 'MEDIUM'])
low_risk = len(df_latest[df_latest['risk_level'] == 'LOW'])

col1, col2, col3, col4 = st.columns(4)
col1.metric("👥 Total Evaluated", f"{total_customers:,}")
col2.metric("🚨 HIGH Risk (Imminent)", f"{high_risk:,}", delta=f"{(high_risk/total_customers)*100:.1f}%", delta_color="inverse")
col3.metric("⚠️ MEDIUM Risk", f"{med_risk:,}", delta=f"{(med_risk/total_customers)*100:.1f}%", delta_color="inverse")
col4.metric("✅ LOW Risk (Safe)", f"{low_risk:,}", delta=f"{(low_risk/total_customers)*100:.1f}%", delta_color="normal")

st.markdown("<br>", unsafe_allow_html=True)

# Organising into tabs for a cleaner interface
tab1, tab2, tab3 = st.tabs(["📊 Executive Summary", "🎯 Retention Action Desk", "🔍 Deep Dive & Config"])

with tab1:
    col_chart1, col_chart2 = st.columns([1.2, 1])
    
    with col_chart1:
        st.subheader("Risk Score Distribution Tracker")
        fig_hist = px.histogram(
            df_latest, 
            x='churn_probability', 
            nbins=30,
            color='risk_level',
            color_discrete_map={'HIGH': '#ef4444', 'MEDIUM': '#f59e0b', 'LOW': '#10b981'},
            opacity=0.8,
            marginal="box"
        )
        fig_hist.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", 
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=40, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_chart2:
        st.subheader("Base Risk Segmentation")
        fig_pie = px.pie(
            df_latest, 
            names='risk_level', 
            color='risk_level',
            color_discrete_map={'HIGH': '#ef4444', 'MEDIUM': '#f59e0b', 'LOW': '#10b981'},
            hole=0.6,
        )
        fig_pie.update_traces(textposition='inside', textinfo='percent+label')
        fig_pie.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", 
            paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_pie, use_container_width=True)

with tab2:
    st.subheader("High-Priority Action List")
    st.markdown("These customers require immediate intervention based on the AI model's assessment.")
    
    high_risk_df = df_latest[df_latest['risk_level'] == 'HIGH'].sort_values(by='churn_probability', ascending=False)
    
    # We display styled dataframe
    st.dataframe(
        high_risk_df[['customer_id', 'churn_probability', 'top_churn_reasons', 'recommended_action']].style.format({"churn_probability": "{:.1%}"}).background_gradient(subset=['churn_probability'], cmap='Reds'),
        use_container_width=True,
        hide_index=True,
        height=400
    )

with tab3:
    st.subheader("Individual Customer Lookup")
    search_id = st.selectbox("Search Customer ID (Type to filter):", df_latest['customer_id'].unique(), index=None, placeholder="e.g. CUST_001155")
    
    if search_id:
        cust = df_latest[df_latest['customer_id'] == search_id].iloc[0]
        
        c1, c2 = st.columns([1, 2])
        with c1:
            st.info(f"### {cust['customer_id']}\nRisk Segment: **{cust['risk_level']}**")
            # Draw a gauge chart for the probability
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = cust['churn_probability'] * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Churn Probability (%)"},
                gauge = {
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "white"},
                    'bar': {'color': "rgba(0,0,0,0)"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 40], 'color': '#10b981'},
                        {'range': [40, 70], 'color': '#f59e0b'},
                        {'range': [70, 100], 'color': '#ef4444'}],
                    'threshold': {
                        'line': {'color': "white", 'width': 4},
                        'thickness': 0.75,
                        'value': cust['churn_probability'] * 100}}))
            fig_gauge.update_layout(margin=dict(l=10, r=10, t=40, b=10), height=250, paper_bgcolor="rgba(0,0,0,0)", font={'color': "white"})
            st.plotly_chart(fig_gauge, use_container_width=True)
            
        with c2:
            st.warning(f"**Key Drivers Identified:**\n\n{cust['top_churn_reasons']}")
            st.success(f"**System Recommendation:**\n\n{cust['recommended_action']}")
            st.markdown(f"*Last Scored: {cust['scoring_date']}*")

    st.divider()
    st.subheader("Model Configuration Details")
    if meta:
        st.write(f"- **Deployed Model Engine:** `{meta.get('best_model_name', 'Unknown')}`")
        st.write("- **Feature Matrix Vectors:** " + ", ".join([f"`{f}`" for f in meta.get('features', [])]))
        st.write(f"- **Feature Scaling Included:** `{'Yes' if meta.get('best_model_name') == 'LogisticRegression' else 'No (Tree-based)' }`")
    else:
        st.write("No operational metadata found.")
