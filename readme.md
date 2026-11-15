# 🚚 Supply Chain Delay Forecasting Using Bidirectional LSTM

<p align="center">
  <b>An AI-Powered Deep Learning System for Predicting Supply Chain Delivery Delays</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/Deep%20Learning-Bidirectional%20LSTM-orange" />
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow" />
  <img src="https://img.shields.io/badge/Backend-Flask-black?logo=flask" />
</p>

---

## 📌 Project Overview

Supply Chain Delay Forecasting is a Deep Learning-based application designed to predict potential shipment delays using a Bidirectional Long Short-Term Memory (BiLSTM) model.

The system analyzes important logistics, environmental, and operational factors such as traffic status, humidity, temperature, inventory level, waiting time, demand forecast, and user purchase frequency to determine the likelihood of shipment delays.

By identifying potential delays in advance, the system aims to support better logistics planning, improve operational efficiency, and enable proactive decision-making.

---

## 🎯 Project Objectives

- Predict potential supply chain delivery delays using deep learning.
- Analyze logistics and environmental factors affecting shipment performance.
- Identify patterns and relationships among supply chain variables.
- Apply Bidirectional LSTM for learning sequential data patterns.
- Support proactive logistics and inventory management.

---

## 🏗️ System Architecture

The proposed system follows a structured workflow from dataset processing to shipment delay prediction.

```mermaid
flowchart TD
    A[Supply Chain Dataset] --> B[Data Preprocessing]
    B --> C[Feature Selection]
    C --> D[MinMax Scaling]
    D --> E[Bidirectional LSTM Model]
    E --> F[Batch Normalization]
    F --> G[Dropout]
    G --> H[Delay Prediction]
    H --> I[Shipment Delay Risk Assessment]
    I --> J[Prediction Output]
```

---

## ⚙️ Key Features

### 1. Supply Chain Data Analysis
- Analyzes logistics and environmental parameters.
- Examines factors influencing shipment delays.
- Identifies important operational patterns.

### 2. Data Preprocessing
- Processes the supply chain dataset.
- Applies feature scaling using MinMax Scaling.
- Prepares input data for deep learning.

### 3. Bidirectional LSTM-Based Prediction
- Uses Bidirectional LSTM architecture.
- Learns patterns from sequential data.
- Captures forward and backward contextual information.

### 4. Model Optimization
- Batch Normalization for improved training stability.
- Dropout to reduce overfitting.
- MinMax Scaling for feature normalization.

### 5. Shipment Delay Forecasting
- Predicts whether a shipment is likely to experience a delay.
- Determines the associated delay risk level.

---

## 📊 Dataset Description

The system uses the following dataset features:

| Feature | Description |
|---|---|
| Traffic Status | Represents traffic conditions |
| Humidity | Environmental humidity |
| Temperature | Environmental temperature |
| Waiting Time | Shipment waiting duration |
| Inventory Level | Available inventory quantity |
| User Transaction Amount | Customer transaction value |
| Demand Forecast | Forecasted product demand |
| User Purchase Frequency | Frequency of customer purchases |
| Logistics Delay | Target variable for delay prediction |

---

## 🧠 Deep Learning Model

The project uses a **Bidirectional Long Short-Term Memory (BiLSTM)** network to analyze supply chain data and predict delivery delays.

### Model Components

| Component | Purpose |
|---|---|
| Bidirectional LSTM | Learns sequential patterns in both directions |
| Batch Normalization | Helps stabilize model training |
| Dropout | Helps reduce overfitting |
| MinMax Scaling | Normalizes input features |

### Prediction Workflow

1. Input supply chain dataset.
2. Preprocess the input features.
3. Normalize the data using MinMax Scaling.
4. Pass the processed data into the Bidirectional LSTM model.
5. Apply the model's training and regularization components.
6. Generate shipment delay predictions.
7. Determine the associated delay risk level.

---

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | TensorFlow / Keras |
| Backend Framework | Flask |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Deep Learning Architecture | Bidirectional LSTM |
| Development Environment | Visual Studio Code |
| Version Control | Git & GitHub |

---

## 📁 Project Structure

```text
Supply-Chain-Delay-Forecasting/
│
├── docs/
│   └── Dataset/
│
├── Main Code/
│   ├── Frontend/
│   └── Backend/
│
└── README.md
```

---

## 🔄 Project Workflow

1. **Dataset Collection:** Collect supply chain and logistics-related data.
2. **Data Preprocessing:** Prepare and clean the input dataset.
3. **Feature Scaling:** Apply MinMax Scaling to normalize the features.
4. **Model Development:** Develop the Bidirectional LSTM architecture.
5. **Model Training:** Train the model using the prepared dataset.
6. **Delay Forecasting:** Generate shipment delay predictions.
7. **Risk Assessment:** Identify the associated shipment delay risk level.

---

## 💻 Installation and Setup

### Prerequisites

- Python 3.x
- Visual Studio Code
- pip package manager

### Step 1: Clone the Repository

```bash
git clone https://github.com/kanishka1304/Supply-Chain-Delay-Forecasting.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Supply-Chain-Delay-Forecasting
```

### Step 3: Install Required Libraries

```bash
pip install tensorflow flask pandas numpy scikit-learn
```

### Step 4: Open the Project

```bash
code .
```

### Step 5: Run the Application

Run the existing backend and frontend entry points according to their project configuration.

---

## 📈 Expected Outcome

The proposed system uses Bidirectional LSTM to analyze supply chain parameters and forecast potential shipment delays.

The prediction output helps identify shipments that may experience delays and their associated risk levels, supporting improved logistics planning and operational decision-making.

---

## 🔮 Future Enhancements

- Real-time shipment tracking.
- Integration with live traffic and weather information.
- Advanced deep learning forecasting techniques.
- Interactive supply chain analytics dashboard.
- Improved delay risk monitoring.
- Cloud-based application deployment.


