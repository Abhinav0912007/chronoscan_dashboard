import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------------------------------------------------------
# Page Config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Medical AI Command Center",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Custom CSS (Dark/Neon Future Theme)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
        /* Global Background */
        .stApp {
            background-color: #0e1117;
            color: #fafafa;
        }
        
        /* Metric Cards */
        .metric-card {
            background-color: #1e2130;
            border: 1px solid #30364d;
            border-radius: 8px;
            padding: 20px;
            text-align: center;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        }
        .metric-label {
            font-size: 14px;
            color: #a0a5b9;
            margin-bottom: 5px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .metric-value {
            font-size: 32px;
            font-weight: 700;
            color: #00e0ff; /* Neon Cyan */
        }
        .metric-delta {
            font-size: 14px;
            color: #00ff9d; /* Neon Green */
        }
        
        /* Sidebar Styling */
        [data-testid="stSidebar"] {
            background-color: #161925;
            border-right: 1px solid #30364d;
        }
        
        /* Headers */
        h1, h2, h3 {
            color: #ffffff;
            font-family: 'Segoe UI', sans-serif;
            font-weight: 600;
        }
        h1 {
            background: -webkit-linear-gradient(45deg, #00e0ff, #ff007a);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 3rem;
            padding-bottom: 1rem;
        }
        
        /* Chart Containers */
        .chart-container {
            background-color: #1e2130;
            border-radius: 10px;
            padding: 15px;
            margin-bottom: 20px;
            border: 1px solid #30364d;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Load Data
# -----------------------------------------------------------------------------
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("final_results.csv")
        # Ensure column names match expected format
        df.columns = df.columns.str.strip()
        return df
    except FileNotFoundError:
        st.error("Error: 'final_results.csv' not found. Please ensure the file is in the same directory.")
        return pd.DataFrame()

df = load_data()

# -----------------------------------------------------------------------------
# Main Dashboard Layout
# -----------------------------------------------------------------------------

# Header
st.markdown("<h1>🧬 Medical AI Performance Dashboard</h1>", unsafe_allow_html=True)
st.markdown("### Real-time analytics for Multi-Modal Medical Imaging Models")
st.markdown("---")

if not df.empty:
    # -------------------------------------------------------------------------
    # Sidebar Filters
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Filter by Modality
        all_modalities = ["All"] + list(df['Modality'].unique())
        selected_modality = st.selectbox("Select Modality", all_modalities, index=0)
        
        # Filter by Anatomy/Class (dependent on Modality)
        if selected_modality != "All":
            filtered_df = df[df['Modality'] == selected_modality]
            avail_classes = ["All"] + list(filtered_df['Anatomy/Class'].unique())
        else:
            filtered_df = df
            avail_classes = ["All"] + list(df['Anatomy/Class'].unique())
            
        selected_class = st.selectbox("Select Anatomy/Class", avail_classes, index=0)

        # Apply Filters
        if selected_class != "All":
            filtered_df = filtered_df[filtered_df['Anatomy/Class'] == selected_class]

        st.markdown("---")
        st.markdown("#### About")
        st.info(
            "This dashboard visualizes model performance (Dice Score) across various medical imaging datasets."
        )

    # -------------------------------------------------------------------------
    # KPI Metrics Row
    # -------------------------------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)

    # Calculate KPIs
    avg_dice = filtered_df['Dice_Score'].mean()
    total_size = filtered_df['Dataset_Size_GB'].sum()
    best_model = filtered_df.loc[filtered_df['Dice_Score'].idxmax()]
    best_modality_name = best_model['Modality']
    best_dice_val = best_model['Dice_Score']
    model_count = len(filtered_df)

    # Custom HTML Metric Cards
    def metric_card(label, value, delta=None):
        delta_html = f'<div class="metric-delta">{delta}</div>' if delta else ""
        return f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {delta_html}
        </div>
        """

    with col1:
        st.markdown(metric_card("Avg Dice Score", f"{avg_dice:.3f}", "Target: > 0.80"), unsafe_allow_html=True)
    with col2:
        st.markdown(metric_card("Total Data Processed", f"{total_size:.1f} GB"), unsafe_allow_html=True)
    with col3:
        st.markdown(metric_card("Best Performing Modality", best_modality_name, f"Score: {best_dice_val}"), unsafe_allow_html=True)
    with col4:
        st.markdown(metric_card("Models Evaluated", str(model_count)), unsafe_allow_html=True)

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Visualizations
    # -------------------------------------------------------------------------
    
    # Row 1: Bar Chart & Sunburst
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown("### 📊 Performance by Anatomy/Class")
        # Bar Chart with robust styling
        fig_bar = px.bar(
            filtered_df.sort_values(by="Dice_Score", ascending=True),
            x="Dice_Score",
            y="Anatomy/Class",
            color="Modality",
            orientation="h",
            text="Dice_Score",
            color_discrete_sequence=px.colors.qualitative.Bold, # Vivid colors
            template="plotly_dark"
        )
        fig_bar.update_traces(texttemplate='%{text:.3f}', textposition='inside')
        fig_bar.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#fafafa"),
            xaxis_title="Dice Score",
            margin=dict(l=0, r=0, t=10, b=0)
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        st.markdown("### 🎯 Modality Distribution")
        # Sunburst Chart
        fig_sun = px.sunburst(
            filtered_df,
            path=['Modality', 'Anatomy/Class'],
            values='Dice_Score', # Sizing by score to emphasize better models
            color='Dice_Score',
            color_continuous_scale='Viridis',
            template="plotly_dark"
        )
        fig_sun.update_layout(
            margin=dict(t=10, l=0, r=0, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#fafafa")
        )
        st.plotly_chart(fig_sun, use_container_width=True)

    # Row 2: Scatter Plot & Advanced Insights
    col_scat, col_raw = st.columns([3, 2])

    with col_scat:
        st.markdown("### 📐 Dataset Size vs. Performance")
        # Scatter Plot
        fig_scat = px.scatter(
            filtered_df,
            x="Dataset_Size_GB",
            y="Dice_Score",
            color="Modality",
            size="Dataset_Size_GB", # Bubble size by dataset size
            hover_name="Anatomy/Class",
            template="plotly_dark",
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig_scat.update_layout(
            plot_bgcolor="rgba(30, 33, 48, 0.5)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#fafafa"),
            xaxis_title="Dataset Size (GB)",
            yaxis_title="Dice Score",
            margin=dict(l=0, r=0, t=10, b=0)
        )
        st.plotly_chart(fig_scat, use_container_width=True)

    with col_raw:
        st.markdown("### 📝 Raw Data Details")
        st.dataframe(
            filtered_df.style.background_gradient(cmap="Blues", subset=["Dice_Score"]),
            use_container_width=True,
            height=350
        )

else:
    st.warning("No data loaded. Please check 'final_results.csv'.")
    
# Footer
st.markdown(
    """
    <div style='text-align: center; color: #666; padding: 20px; font-size: 12px;'>
        Built for Hackathon 2026 | Powered by Streamlit & Plotly
    </div>
    """,
    unsafe_allow_html=True
)
