# backend.py
# ---------------------------
# Green AI Smart Irrigation - Backend (AI + Flask)
# ---------------------------

from flask import Flask, request, jsonify, render_template
from sklearn.tree import DecisionTreeClassifier
import numpy as np

app = Flask(_name_)

# ---------------------------
# Step 1: Train Green AI Model (Decision Tree)
# ---------------------------
# Training Data -> [Soil Moisture %, Temperature °C, Rainfall mm]
X = np.array([
    [10, 35, 0],
    [20, 30, 0],
    [30, 25, 5],
    [40, 22, 10],
    [50, 20, 15],
    [60, 18, 20],
    [70, 22, 10],
    [80, 25, 5],
    [90, 30, 0],
])

# Labels -> 1 = Pump ON, 0 = Pump OFF
y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0])

# Train lightweight model
model = DecisionTreeClassifier(max_depth=3)
model.fit(X, y)

# ---------------------------
# Step 2: Flask Routes
# ---------------------------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    soil = float(data['soil'])
    temp = float(data['temp'])
    rain = float(data['rain'])

    # Predict
    input_data = np.array([[soil, temp, rain]])
    result = model.predict(input_data)[0]

    if result == 1:
        message = f"💧 Pump ON | Soil={soil}% | Temp={temp}°C | Rain={rain}mm"
    else:
        message = f"🌤 Pump OFF | Soil={soil}% | Temp={temp}°C | Rain={rain}mm"

    return jsonify({'prediction': int(result), 'message': message})

if _name_ == '_main_':
    app.run(debug=True)