# Self-Evolving Neural Network for Adaptive Prediction

This repository implements an **Evolutionary Neural Architecture Search (NAS)** pipeline designed for classifying anomalies in OPSSAT-AD satellite telemetry data. 

---

## 🌌 Project Overview (For Everyone)
Imagine a satellite orbiting Earth, carrying out important science missions. If a sensor malfunctions, a battery degrades, or cosmic radiation hits the onboard computer, the satellite must detect this "anomaly" instantly to prevent permanent damage or mission failure.

Usually, engineers write rigid monitoring rules or train static AI models. However, space environments are highly unpredictable. 

This project implements a **Self-Evolving Neural Network**. Instead of human engineers guessing the best shape and size for the AI model, the system uses a **Genetic Algorithm** (inspired by natural selection) to automatically search for, mutate, and evolve the most efficient and accurate neural network structure to identify anomalies.

---

## 🛰️ What is Satellite Telemetry & OPSSAT-AD?
*   **Telemetry**: The stream of health indicators (voltages, temperatures, reaction wheel speeds, signal strengths) sent from the satellite in orbit down to Earth.
*   **OPS-SAT**: A 3U CubeSat launched by the European Space Agency (ESA) in 2019 that acts as a flying software laboratory.
*   **OPSSAT-AD**: A real-world dataset compiled from OPS-SAT telemetry containing labeled examples of normal operations (`0`) and abnormal behaviors or hardware glitches (`1`).

---

## 🧬 How the Tech Stack Works
The project handles three core phases:
1.  **Feature Processing**: Telemetry signals are split into windows, and key statistics (like variance and peak counts) are computed to describe the signal's shape.
2.  **Evolutionary Search (Genetic Algorithm)**:
    *   **DNA (Genomes)**: Each network configuration (number of layers, neurons, activation functions, dropout, and learning rate) is stored as a "genome."
    *   **Fitness Evaluation**: Models are trained and tested. Their fitness score is computed based on their anomaly detection success (F1-score) minus a penalty for model size. This forces the algorithm to choose lightweight networks suited for power-constrained satellite CPUs.
    *   **Mutation & Selection**: The best architectures survive. New ones are spawned by mutating parents (adding/removing layers, modifying neurons).
3.  **Visualization Dashboard**: The best-evolved model is saved and loaded into an interactive Streamlit app.

---

## 📊 Telemetry Feature Definitions
When using the dashboard's **Prediction Center**, you can input several sensor statistics. Here is what they represent:
*   **`sampling` / `duration` / `len`**: The sample resolution, duration (seconds), and total data point count in the telemetry window.
*   **`mean` / `var` / `std`**: The average sensor value, its variance (instability), and standard deviation.
*   **`kurtosis`**: Measures the frequency of extreme outliers. **High kurtosis indicates sudden spikes or glitches** (a strong sign of an anomaly).
*   **`skew`**: The asymmetry of the sensor reading distribution.
*   **`n_peaks` / `smooth10_n_peaks` / `smooth20_n_peaks`**: Counts of signal spikes before and after smoothing, helping separate true anomalies from high-frequency noise.
*   **`diff_peaks` / `diff_var`**: Instability and rates of change in how fast the sensor value shifts.
*   **`gaps_squared`**: Gaps in telemetry transmissions, indicating signal loss or computer reboots.

---

## 🛠️ Installation & Setup
Make sure you have Python 3.10, 3.11, or 3.12 installed.

1.  **Navigate to the project folder**:
    ```powershell
    cd "D:\AIML\Self-Evolving Neural Network for Adaptive Prediction"
    ```
2.  **Create a Virtual Environment**:
    ```powershell
    python -m venv .venv
    ```
3.  **Activate the Virtual Environment**:
    *   **Windows (PowerShell)**:
        ```powershell
        .\.venv\Scripts\Activate.ps1
        ```
    *   **Windows (Command Prompt)**:
        ```cmd
        .\.venv\Scripts\activate.bat
        ```
4.  **Install dependencies**:
    ```powershell
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    python -m pip install -e .
    ```

---

## 🚀 Running the Project
Execute the pipeline stages using the command line:

### 1. Download the Telemetry Dataset
```powershell
python -m self_evolving_nn download-data
```

### 2. Train the Fixed Baseline Model
Trains a standard, non-evolving neural network structure to serve as a benchmark.
```powershell
python -m self_evolving_nn train-baseline
```

### 3. Run the Evolutionary Architecture Search
*   **Quick search** (smoke test to verify evolution runs):
    ```powershell
    python -m self_evolving_nn evolve --quick
    ```
*   **Full search** (runs evolution over multiple generations):
    ```powershell
    python -m self_evolving_nn evolve
    ```

### 4. Evaluate the Best Model
```powershell
python -m self_evolving_nn evaluate
```

### 5. Launch the Streamlit Dashboard
```powershell
streamlit run app.py
```

---

## 🖥️ Streamlit Interactive Dashboard Pages
The dashboard is split into 8 detailed research-grade sections:
1.  **Project Overview**: High-level objectives and visual workflow diagrams.
2.  **Dataset Explorer**: Inspects column counts, anomaly distributions, and correlation heatmaps.
3.  **Live Evolution Dashboard**: Interactive charts showing fitness, accuracy, and model size across generations.
4.  **Neural Network Visualizer**: Renders the layer architecture of the best model using Graphviz.
5.  **Prediction Center**: Submit custom telemetry stats to classify anomalies and compute confidence scores.
6.  **Self Evolution Simulator**: Animates how the system records new predictions and simulates an online mutation cycle.
7.  **Evolution History**: Complete filterable list of all evaluated candidate models.
8.  **Model Explainability (SHAP)**: Shows which sensor readings had the highest impact on making the anomaly prediction.
