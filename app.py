from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load("student_pass_model.pkl")

@app.route('/')
def home():
    return "Student Pass/Fail Prediction API"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    
    study_hours = data['study_hours']
    attendance = data['attendance']
    
    input_data = np.array([[study_hours, attendance]])
    prediction = model.predict(input_data)
    
    result = "PASS" if prediction[0] == 1 else "FAIL"
    
    return jsonify({'prediction': result})

if __name__ == '__main__':
    app.run(debug=True)
