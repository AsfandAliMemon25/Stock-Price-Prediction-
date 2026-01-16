from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd

# ------------------------------
# Load trained model and scaler
# ------------------------------
model = joblib.load("stock_model.pkl")          # your trained model
# scaler = joblib.load("scaler.pkl")           # uncomment if you used scaling

# ------------------------------
# Initialize Flask app
# ------------------------------
app = Flask(__name__)

# ------------------------------
# Health check endpoint
# ------------------------------
@app.route('/')
def home():
    return "Stock Price Prediction API is running!"

# ------------------------------
# Prediction endpoint
# ------------------------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from request
        data = request.get_json(force=True)
        
        # Convert JSON to dataframe or numpy array
        input_data = pd.DataFrame([data])
        
        # Apply scaler if needed
        # input_data = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_data)
        
        # If model returns array, get first element
        result = prediction[0] if hasattr(prediction, '__len__') else prediction
        
        # Return as JSON
        return jsonify({"prediction": float(result)})

    except Exception as e:
        return jsonify({"error": str(e)})

# ------------------------------
# Run the API
# ------------------------------
if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)
