from flask import Flask, request, jsonify
import joblib
import pandas as pd
from flask_cors import CORS


app = Flask(__name__)
CORS(app)   # 👈 THIS LINE FIXES YOUR ISSUE


# --------------------------------------------------
# Load Model & Feature Columns
# --------------------------------------------------
model = joblib.load("lung_cancer_model.pkl")
FEATURE_COLUMNS = joblib.load("feature_columns.pkl")

# --------------------------------------------------
# Mean values for remaining features
# (Preferably computed from dataset once)
# --------------------------------------------------
FEATURE_MEANS = {
    'Age': 45,
    'Smoking': 5,
    'Alcohol use': 3,
    'Genetic Risk': 4,
    'Air Pollution': 4,
    'Dust Allergy': 3,
    'Occupational Hazards': 3,
    'Frequent Cold': 2,
    'Dry Cough': 3,
    'Snoring': 2,
    'Shortness of Breath': 3
}

# --------------------------------------------------
# Prediction API
# --------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    # Start with mean values
    input_data = FEATURE_MEANS.copy()

    # Override with frontend inputs (Top 6)
    input_data.update({
        'Coughing of Blood': data['coughing_of_blood'],
        'Passive Smoker': data['passive_smoker'],
        'Obesity': data['obesity'],
        'Wheezing': data['wheezing'],
        'Fatigue': data['fatigue'],
        'Chest Pain': data['chest_pain']
    })

    # Create DataFrame in correct column order
    df = pd.DataFrame([input_data], columns=FEATURE_COLUMNS)

    # Predict
    prediction = model.predict(df)[0]

    # Message mapping
    if prediction == "Low":
        message = "Low chances – get a checkup"
    elif prediction == "Medium":
        message = "Medium chances – get a health checkup from hospital"
    else:
        message = "High chances – Visit hospital, it is serious"

    return jsonify({
        "risk_level": prediction,
        "message": message
    })

# --------------------------------------------------
# Run App
# --------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
