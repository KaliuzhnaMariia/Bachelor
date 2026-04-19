import streamlit as st
import pandas as pd
import numpy as np
import time

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Recommender System", layout="wide")

# --- LOADING FUNCTIONS (Cached for performance) ---
@st.cache_resource
def load_model(model_name, data_size):
    """
    Logic for loading your .pth files will go here.
    For now, this is just a dummy function to simulate loading.
    """
    time.sleep(1) # Simulate loading time
    # In reality, it will look something like this:
    # model = WideAndDeepNet(...)
    # model.load_state_dict(torch.load(f"weights/{model_name}_{data_size}.pth"))
    # model.eval()
    return f"Loaded {model_name} model on {data_size} data"

@st.cache_data
def load_metrics(model_name, data_size):
    """
    Returns pre-saved metrics for display.
    """
    # Dummy data for UI demonstration. 
    # Larger data volume results in better metrics.
    base_rmse = {"100k": 0.95, "1M": 0.88, "2.5M": 0.82}[data_size]
    if model_name == "Wide & Deep":
        base_rmse -= 0.05 # Wide & Deep performs better
    elif model_name == "NCF":
        base_rmse -= 0.02
        
    return {
        "RMSE": round(base_rmse, 4),
        "Precision": round(1 - (base_rmse / 2), 4),
        "Recall": round(1 - (base_rmse / 2.5), 4)
    }

# --- SIDEBAR ---
st.sidebar.title("System Settings")

selected_model = st.sidebar.selectbox(
    "Select model architecture:",
    ["SVD (Baseline)", "NCF", "Wide & Deep"]
)

selected_size = st.sidebar.radio(
    "Training data volume:",
    ["100k", "1M", "2.5M"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "This panel controls which saved weights (checkpoints) "
    "are loaded into memory to generate recommendations."
)

# Load the selected model "under the hood"
model = load_model(selected_model, selected_size)
metrics = load_metrics(selected_model, selected_size)

# --- MAIN WINDOW ---
st.title("Deep Learning in Recommender Systems")
st.markdown(f"**Current Configuration:** Model `{selected_model}` | Data `{selected_size}`")

# Create two tabs
tab_analytics, tab_inference = st.tabs(["Analytics & Metrics", "Generate Recommendations"])

# --- TAB 1: ANALYTICS ---
with tab_analytics:
    st.header("Model Evaluation")
    
    # Display metrics as metric cards
    col1, col2, col3 = st.columns(3)
    col1.metric("RMSE (Root Mean Square Error)", metrics["RMSE"], delta="-0.01" if selected_size == "2.5M" else None)
    col2.metric("Precision@K", metrics["Precision"])
    col3.metric("Recall@K", metrics["Recall"])
    
    st.subheader("Training Curve (Loss)")
    st.info("Here you can display a matplotlib or plotly chart showing the Loss curve for the selected configuration.")
    # st.pyplot(your_matplotlib_figure) or st.image("plot.png")

# --- TAB 2: INFERENCE (RECOMMENDATIONS) ---
with tab_inference:
    st.header("Personalized Recommendations")
    
    user_id = st.number_input("Enter User ID (e.g., 42):", min_value=1, value=1, step=1)
    
    if st.button("Generate Recommendations", type="primary"):
        with st.spinner('Analyzing history and generating predictions...'):
            time.sleep(1.5) # Simulate neural network forward pass
            
            # --- User History Section ---
            st.subheader(f"Viewing history for User {user_id}:")
            # Actual dataframe call will go here
            history_df = pd.DataFrame({
                "Movie Title": ["The Matrix", "Inception", "Interstellar"],
                "Genres": ["Action|Sci-Fi", "Action|Sci-Fi|Thriller", "Adventure|Sci-Fi"],
                "Rating": [5.0, 4.5, 5.0]
            })
            st.dataframe(history_df, use_container_width=True)
            
            # --- Results Section ---
            st.subheader("Recommended for you:")
            # Output from your get_user_recommendations function will go here
            recs_df = pd.DataFrame({
                "Movie Title": ["Blade Runner 2049", "Tenet", "Arrival"],
                "Genres": ["Sci-Fi|Thriller", "Action|Sci-Fi", "Drama|Sci-Fi"],
                "Predicted Rating": [4.8, 4.6, 4.5]
            })
            st.table(recs_df)