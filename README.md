
# User Survival Data Analysis and Model Deployment

This repository contains the complete pipeline for ingesting, processing, and deploying a **UserSurvival dataset** machine learning model. The pipeline includes the following stages:

1. **Data Ingestion** from **Google Cloud Storage (GCS)** into **PostgreSQL** via **Airflow**.
2. **Feature Store** using **Redis** for fast access to preprocessed features.
3. **Model Training** on the processed data.
4. **Flask App** for serving the model predictions.
5. **Data Drift Tracking** using **Alibi Detect**, with visualization in **Prometheus** and **Grafana**.

## 📝 Project Overview

The **Titanic dataset** was used to build a model that predicts whether a passenger survived or not based on several features like age, sex, class, etc. The full data pipeline involves ingestion, feature engineering, model training, and drift detection.

### **Technologies Used:**
- **Airflow**: For orchestrating the data pipeline.
- **PostgreSQL**: For storing ingested data.
- **Pandas**: For data manipulation and preprocessing.
- **Redis**: For storing preprocessed features in a **feature store**.
- **Scikit-learn**: For model training.
- **Flask**: For serving the model via a web API.
- **Alibi Detect**: For monitoring **data drift**.
- **Prometheus**: For tracking performance metrics.
- **Grafana**: For visualizing model performance and data drift.

---

## 📊 Data Pipeline

### **1. Data Ingestion from Google Cloud Storage (GCS) to PostgreSQL:**

The raw Titanic dataset is stored in a **GCP bucket**, and Airflow orchestrates the following steps:

1. The dataset is **ingested from GCS** into **PostgreSQL** using **Airflow's GCS operators**.
2. The **PostgreSQL connection** is used to store the data in the database, which is then used for further processing.

```python
# Airflow task to download and store data in PostgreSQL
download_file = GCSToLocalFilesystemOperator(
    task_id="download_file",
    bucket="your-gcs-bucket",
    object_name="Titanic-Dataset.csv",
    filename="/tmp/Titanic-Dataset.csv",
)
```

### **2. Feature Engineering and Feature Store (Redis):**

Once the data is ingested, **feature engineering** is performed to create relevant features. These features are then stored in **Redis**, which acts as a **feature store** for quick access during training.

```python
import redis
import pandas as pd

# Connect to Redis
r = redis.StrictRedis(host='localhost', port=6379, db=0)

# Example of storing features in Redis
r.set('feature_1', df['feature_1'].to_json())
```

### **3. Model Training:**

After the features are stored in Redis, the model is trained using **Scikit-learn**.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Train the model
X = df[FEATURES]
y = df['Survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save the trained model
import joblib
joblib.dump(model, 'titanic_model.pkl')
```

### **4. Flask App for Model Serving:**

The model is deployed via a **Flask web app** for serving predictions on incoming data.

```python
from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)
model = joblib.load('titanic_model.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    prediction = model.predict([data['features']])
    return jsonify({'prediction': prediction[0]})

if __name__ == '__main__':
    app.run(debug=True)
```

### **5. Data Drift Detection:**

**Alibi Detect** is used for **data drift detection**. We monitor if the incoming data distribution deviates significantly from the training data.

```python
from alibi.detect import RandomCutForest
from sklearn.preprocessing import StandardScaler

# Assuming features were scaled before training
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Initialize drift detection model
drift_detector = RandomCutForest(X_train_scaled.shape[1])
drift_detector.fit(X_train_scaled)

# Check for drift on new data
X_new = scaler.transform(new_data)  # Transform new data
drift_score = drift_detector.score(X_new)
```

### **6. Monitoring with Prometheus and Grafana:**

We monitor and track **metrics** such as model performance and data drift using **Prometheus** and visualize them in **Grafana**.

#### **Prometheus** Configuration:

Prometheus scrapes and stores metrics from the Flask API, where metrics like prediction time, drift score, and model accuracy are exposed via an HTTP endpoint.

```python
from prometheus_client import start_http_server, Summary

# Create a metric to track prediction time
PREDICTION_TIME = Summary('prediction_time_seconds', 'Time spent predicting')

@app.route('/predict', methods=['POST'])
@PREDICTION_TIME.time()  # Measure prediction time
def predict():
    # Model prediction logic
    return jsonify({'prediction': prediction[0]})
```

#### **Grafana** Dashboard:

Grafana is used to create a dashboard that visualizes these metrics (e.g., drift score, model accuracy, prediction time).

---

## 📊 Testing and Notebook

- **Model testing** was carried out in a Jupyter notebook, where the model was evaluated on a test set, and performance metrics were calculated (e.g., accuracy, precision, recall).
  
```python
from sklearn.metrics import accuracy_score
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
```

---

## 🛠️ Code Modularization

The entire pipeline was modularized into the following **Python scripts** for better maintainability and clarity:
- `data_ingestion.py`: Handles GCS data download and storage into PostgreSQL.
- `feature_engineering.py`: Preprocesses the data and stores features in Redis.
- `model_training.py`: Trains the machine learning model and saves it.
- `app.py`: The Flask web application that serves the model.

---

## 🔧 Setup and Run

1. **Install Dependencies**:
   - You can install the necessary libraries using `pip`:
     ```bash
     pip install -r requirements.txt
     ```

2. **Run the Flask App**:
   - Start the Flask web app by running:
     ```bash
     python app.py
     ```

3. **Start Prometheus and Grafana**:
   - **Prometheus**: Start by running Prometheus and configuring it to scrape metrics from the Flask app.
   - **Grafana**: Set up dashboards to visualize the data drift and model performance metrics.

---

## 📝 Author

**David Godiah**  
Machine Learning Engineer | Data Scientist  
GitHub: [@DavidIbrahimG](https://github.com/DavidIbrahimG)

---

## 📜 License

MIT License – free to use, distribute, and modify with credit.
