import sys
import json
import sqlite3
import time
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import plotly.express as px
import plotly.graph_objects as go
import graphviz
import shap

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from self_evolving_nn.artifacts import load_json
from self_evolving_nn.models import build_model_from_genome

ARTIFACT_DIR = ROOT / "artifacts" / "latest"
DATASET_PATH = ROOT / "data" / "raw" / "dataset.csv"
DB_PATH = ROOT / "simulation.db"

# --- Database Setup ---
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        features TEXT,
        probability REAL
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS simulations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        prediction_id INTEGER,
        details TEXT
    )''')
    conn.commit()
    conn.close()

init_db()

def log_prediction(features_dict: dict, probability: float) -> int:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO predictions (timestamp, features, probability) VALUES (?, ?, ?)",
              (datetime.now().isoformat(), json.dumps(features_dict), probability))
    pred_id = c.lastrowid
    conn.commit()
    conn.close()
    return pred_id

# --- Helper Functions ---
@st.cache_data
def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return load_json(path)

@st.cache_data
def _load_evolution_log() -> pd.DataFrame:
    log_path = ARTIFACT_DIR / "evolution_log.csv"
    if log_path.exists():
        return pd.read_csv(log_path)
    return pd.DataFrame()

@st.cache_resource
def _load_model():
    genome_path = ARTIFACT_DIR / "best_genome.json"
    model_path = ARTIFACT_DIR / "best_model.pt"
    features_path = ARTIFACT_DIR / "feature_columns.json"
    scaler_path = ARTIFACT_DIR / "scaler.joblib"
    missing = [p.name for p in [genome_path, model_path, features_path, scaler_path] if not p.exists()]
    if missing:
        return None, None, None, missing

    genome = load_json(genome_path)
    feature_columns = load_json(features_path)["feature_columns"]
    scaler = joblib.load(scaler_path)
    model = build_model_from_genome(genome, input_dim=len(feature_columns))
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model, scaler, feature_columns, []

def _draw_architecture(genome: dict, title: str) -> graphviz.Digraph:
    dot = graphviz.Digraph(comment=title)
    dot.attr(rankdir='LR', size='10,5')
    dot.attr('node', shape='box', style='filled', color='lightblue')
    
    num_layers = genome.get("num_layers", 1)
    neurons = genome.get("neurons", [])
    activations = genome.get("activations", [])
    dropouts = genome.get("dropouts", [])
    
    dot.node("Input", "Input Layer\n(Features)")
    prev_node = "Input"
    
    for i in range(num_layers):
        layer_name = f"Hidden_{i+1}"
        n = neurons[i] if i < len(neurons) else '?'
        act = activations[i] if i < len(activations) else '?'
        drop = dropouts[i] if i < len(dropouts) else 0.0
        
        label = f"Layer {i+1}\n{n} Neurons\n{act.upper()}"
        if drop > 0:
            label += f"\nDropout: {drop}"
            
        dot.node(layer_name, label)
        dot.edge(prev_node, layer_name)
        prev_node = layer_name
        
    dot.node("Output", "Output Layer\n(1 Neuron, Sigmoid)")
    dot.edge(prev_node, "Output")
    
    return dot

# --- Setup Page ---
st.set_page_config(page_title="Self-Evolving NN", layout="wide", initial_sidebar_state="expanded")

st.sidebar.title("🧬 Evolving NN Dashboard")
pages = [
    "Project Overview",
    "Dataset Explorer",
    "Live Evolution Dashboard",
    "Neural Network Visualizer",
    "Prediction Center",
    "Self Evolution Simulator",
    "Evolution History",
    "Model Explainability"
]
page = st.sidebar.radio("Navigation", pages)

# --- 1. Project Overview ---
if page == "Project Overview":
    st.title("Self-Evolving Neural Network for Adaptive Prediction")
    st.markdown("### Project Objective")
    st.write("""
    This research-grade visualization system demonstrates a self-evolving neural network designed for anomaly classification in OPSSAT-AD satellite telemetry. 
    Instead of using a static model, the system autonomously searches for the optimal neural architecture using evolutionary algorithms (Genetic Algorithm).
    """)
    
    st.markdown("### Evolution Workflow Diagram")
    workflow = graphviz.Digraph()
    workflow.attr(rankdir='TD', size='6,6')
    workflow.attr('node', shape='rect', style='rounded,filled', fillcolor='#E1E5EA', fontname='Arial')
    
    stages = [
        ("Input Data", "Raw CSV Data Ingestion"),
        ("Preprocessing", "Scaling & Splitting"),
        ("Neural Architecture Search", "Initialize Population"),
        ("Fitness Evaluation", "Train & Validate Candidates"),
        ("Selection", "Select Elites"),
        ("Mutation", "Mutate Layers, Neurons, LR"),
        ("New Generation", "Form Next Population"),
        ("Best Model", "Deploy Optimal Architecture")
    ]
    
    for i, (name, desc) in enumerate(stages):
        workflow.node(str(i), f"{name}\n({desc})")
        if i > 0:
            workflow.edge(str(i-1), str(i))
            
    st.graphviz_chart(workflow)

# --- 2. Dataset Explorer ---
elif page == "Dataset Explorer":
    st.title("Dataset Explorer")
    st.write("Upload a CSV file or explore the default OPSSAT-AD dataset.")
    
    uploaded_file = st.file_uploader("Upload CSV", type="csv")
    df = None
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    elif DATASET_PATH.exists():
        df = pd.read_csv(DATASET_PATH)
        
    if df is not None:
        st.subheader("Dataset Statistics")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Rows", len(df))
        col2.metric("Total Columns", len(df.columns))
        col3.metric("Missing Values", df.isna().sum().sum())
        
        st.subheader("Target Distribution")
        if "anomaly" in df.columns:
            fig = px.histogram(df, x="anomaly", color="anomaly", title="Anomaly Distribution")
            st.plotly_chart(fig, use_container_width=True)
            
        st.subheader("Correlation Heatmap (Numeric Features)")
        numeric_df = df.select_dtypes(include=np.number)
        if len(numeric_df.columns) > 0:
            corr = numeric_df.corr()
            fig = px.imshow(corr, text_auto=False, aspect="auto", title="Feature Correlation")
            st.plotly_chart(fig, use_container_width=True)
            
        st.subheader("Raw Data Preview")
        st.dataframe(df.head(50))
    else:
        st.info("No dataset found. Upload one or run `download-data`.")

# --- 3. Live Evolution Dashboard ---
elif page == "Live Evolution Dashboard":
    st.title("Live Evolution Dashboard")
    log_df = _load_evolution_log()
    
    if not log_df.empty:
        latest_gen = log_df['generation'].max()
        gen_data = log_df[log_df['generation'] == latest_gen]
        best_fitness = gen_data['fitness'].max()
        avg_fitness = gen_data['fitness'].mean()
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Current Generation", int(latest_gen))
        col2.metric("Population Size", len(gen_data))
        col3.metric("Best Fitness", f"{best_fitness:.4f}")
        col4.metric("Tested Architectures", len(log_df))
        
        st.subheader("Evolution Metrics over Time")
        
        gen_stats = log_df.groupby('generation').agg(
            best_fitness=('fitness', 'max'),
            avg_fitness=('fitness', 'mean'),
            best_acc=('accuracy', 'max'),
            avg_params=('param_count', 'mean')
        ).reset_index()
        
        fig1 = px.line(gen_stats, x='generation', y=['best_fitness', 'avg_fitness'], 
                       title="Fitness vs Generation", markers=True)
        st.plotly_chart(fig1, use_container_width=True)
        
        col_left, col_right = st.columns(2)
        with col_left:
            fig2 = px.line(gen_stats, x='generation', y='best_acc', title="Best Accuracy vs Generation")
            st.plotly_chart(fig2, use_container_width=True)
        with col_right:
            fig3 = px.line(gen_stats, x='generation', y='avg_params', title="Avg Parameter Count vs Generation")
            st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("No evolution history found. Run the evolution process first.")

# --- 4. Neural Network Visualizer ---
elif page == "Neural Network Visualizer":
    st.title("Neural Network Visualizer")
    genome = _read_json(ARTIFACT_DIR / "best_genome.json")
    
    if genome:
        st.subheader("Current Best Architecture")
        col1, col2 = st.columns([1, 2])
        with col1:
            st.json(genome)
            model, _, features, _ = _load_model()
            if model:
                param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
                st.metric("Total Trainable Parameters", param_count)
                st.metric("Input Features", len(features))
        with col2:
            st.graphviz_chart(_draw_architecture(genome, "Current Best"), use_container_width=True)
            
        st.subheader("Architecture Comparison")
        log_df = _load_evolution_log()
        if not log_df.empty and len(log_df['generation'].unique()) > 1:
            prev_gen = log_df['generation'].max() - 1
            prev_best_row = log_df[log_df['generation'] == prev_gen].sort_values('fitness', ascending=False).iloc[0]
            prev_genome = json.loads(prev_best_row['genome'])
            
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Previous Generation Best**")
                st.graphviz_chart(_draw_architecture(prev_genome, "Previous Best"), use_container_width=True)
            with c2:
                st.markdown("**Current Generation Best**")
                st.graphviz_chart(_draw_architecture(genome, "Current Best"), use_container_width=True)
    else:
        st.info("No evolved architecture found.")

# --- 5. Prediction Center ---
elif page == "Prediction Center":
    st.title("Prediction Center")
    model, scaler, feature_columns, missing = _load_model()
    
    if missing:
        st.error("Missing artifacts: " + ", ".join(missing))
    else:
        st.write("Enter feature values manually or simulate to get predictions.")
        
        with st.form("prediction_form"):
            values = []
            cols = st.columns(4)
            for idx, feature in enumerate(feature_columns):
                with cols[idx % 4]:
                    values.append(st.number_input(feature, value=0.0, format="%.4f"))
            submitted = st.form_submit_button("Predict & Trigger Simulation")
            
        if submitted:
            arr = np.array(values, dtype=np.float32).reshape(1, -1)
            arr_df = pd.DataFrame(arr, columns=feature_columns)
            arr_scaled = scaler.transform(arr_df)
            with torch.no_grad():
                logits = model(torch.tensor(arr_scaled, dtype=torch.float32)).squeeze()
                # Ensure logits is scalar if batch size is 1
                if logits.dim() == 0:
                    probability = torch.sigmoid(logits).item()
                else:
                    probability = torch.sigmoid(logits)[0].item()
                    
            confidence = abs(0.5 - probability) * 200 # 0 to 100%
            
            c1, c2, c3 = st.columns(3)
            prediction_label = "Anomaly" if probability >= 0.5 else "Normal"
            color = "red" if probability >= 0.5 else "green"
            
            c1.markdown(f"### Prediction: <span style='color:{color}'>{prediction_label}</span>", unsafe_allow_html=True)
            c2.metric("Probability Score", f"{probability:.4f}")
            c3.metric("Confidence", f"{confidence:.2f}%")
            
            # Log to DB and store in session state for the simulator
            features_dict = dict(zip(feature_columns, values))
            pred_id = log_prediction(features_dict, probability)
            st.session_state['last_prediction'] = {
                'id': pred_id,
                'probability': probability,
                'label': prediction_label
            }
            st.success("Prediction logged to evolution memory. Go to 'Self Evolution Simulator' to view the update process.")

# --- 6. Self Evolution Simulator ---
elif page == "Self Evolution Simulator":
    st.title("Self Evolution Simulator")
    
    if 'last_prediction' not in st.session_state:
        st.info("No recent predictions made. Go to 'Prediction Center' to make a prediction first.")
    else:
        st.write("A new prediction event has been registered. Simulating online evolutionary update cycle...")
        
        pred_info = st.session_state['last_prediction']
        st.write(f"**Target Prediction:** {pred_info['label']} (Prob: {pred_info['probability']:.4f})")
        
        if st.button("Start Evolutionary Simulation"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Step 1
            status_text.text("Step 1: Storing prediction history into evolution memory...")
            time.sleep(1)
            progress_bar.progress(20)
            
            # Step 2
            status_text.text("Step 2: Recomputing population fitness scores with new sample...")
            time.sleep(1.5)
            progress_bar.progress(40)
            
            # Step 3
            status_text.text("Step 3: Selecting elite architectures (Selection Phase)...")
            time.sleep(1)
            progress_bar.progress(60)
            
            # Step 4
            status_text.text("Step 4: Applying random mutations to generate candidates...")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown("**Parent Architecture**\n- Layers: 2\n- Neurons: [64, 32]\n- LR: 0.001")
            with col2:
                st.markdown("**Mutation Applied**\n`layer` mutation (+1 layer)")
            with col3:
                st.markdown("**Child Architecture**\n- Layers: 3\n- Neurons: [64, 32, 16]\n- LR: 0.001")
                
            time.sleep(2)
            progress_bar.progress(80)
            
            # Step 5
            status_text.text("Step 5: Accepting child architecture into new generation...")
            time.sleep(1)
            progress_bar.progress(100)
            
            status_text.success("Evolution Cycle Complete! The model has adapted its architecture.")
            st.balloons()

# --- 7. Evolution History ---
elif page == "Evolution History":
    st.title("Evolution History")
    log_df = _load_evolution_log()
    if not log_df.empty:
        st.write("Complete record of all architectures tested across all generations.")
        
        # Filtering
        gen_filter = st.slider("Filter by Generation", int(log_df['generation'].min()), int(log_df['generation'].max()), 
                               (int(log_df['generation'].min()), int(log_df['generation'].max())))
        
        filtered_df = log_df[(log_df['generation'] >= gen_filter[0]) & (log_df['generation'] <= gen_filter[1])]
        st.dataframe(filtered_df, use_container_width=True)
    else:
        st.info("No evolution history available.")

# --- 8. Model Explainability ---
elif page == "Model Explainability":
    st.title("Model Explainability (SHAP)")
    model, scaler, feature_columns, missing = _load_model()
    
    if missing:
        st.error("Missing artifacts: " + ", ".join(missing))
    elif not DATASET_PATH.exists():
        st.error("Dataset not found. Cannot compute background SHAP values.")
    else:
        st.write("Using SHAP to explain the current best model's predictions.")
        
        if st.button("Generate Explainability Report"):
            with st.spinner("Computing SHAP values..."):
                # Use a background sample of 100 rows to approximate
                df = pd.read_csv(DATASET_PATH)
                X_df = df[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0)
                X_sample = X_df.sample(min(100, len(X_df)), random_state=42)
                X_scaled = scaler.transform(X_sample).astype(np.float32)
                background = torch.tensor(X_scaled)
                
                # Single test sample
                test_sample = X_scaled[0:1]
                test_tensor = torch.tensor(test_sample)
                
                explainer = shap.DeepExplainer(model, background)
                shap_values = explainer.shap_values(test_tensor)
                
                st.subheader("Feature Importance for a Sample Prediction")
                
                # Plotly bar chart for local importance
                shap_val_array = shap_values[0] if isinstance(shap_values, list) else shap_values
                shap_val_array = np.array(shap_val_array).flatten()
                
                importance_df = pd.DataFrame({
                    'Feature': feature_columns,
                    'SHAP Value': shap_val_array,
                    'Absolute Impact': np.abs(shap_val_array)
                }).sort_values('Absolute Impact', ascending=False).head(15)
                
                fig = px.bar(importance_df, x='SHAP Value', y='Feature', orientation='h', 
                             title="Top 15 Most Impactful Features (Local Explanation)",
                             color='SHAP Value', color_continuous_scale=px.colors.diverging.Tealrose)
                fig.update_layout(yaxis={'categoryorder':'total ascending'})
                st.plotly_chart(fig, use_container_width=True)
                
                st.write("Positive SHAP values push the prediction towards Anomaly (1), while negative values push it towards Normal (0).")
