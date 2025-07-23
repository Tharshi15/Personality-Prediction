from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
import os

app = Flask(__name__)

# Load the trained model and label encoders
model = joblib.load('model/rf_model.pkl')
label_encoders = joblib.load('model/label_encoders.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/home')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        data = {
            'Time_spent_Alone': float(request.form['time_alone']),
            'Stage_fear': request.form['stage_fear'],
            'Social_event_attendance': float(request.form['social_events']),
            'Going_outside': float(request.form['going_outside']),
            'Drained_after_socializing': request.form['drained'],
            'Friends_circle_size': float(request.form['friends_circle']),
            'Post_frequency': float(request.form['post_frequency'])
        }
        
        # Create DataFrame
        input_data = pd.DataFrame([data])
        
        # Encode categorical features
        input_data['Stage_fear'] = label_encoders['Stage_fear'].transform(input_data['Stage_fear'])
        input_data['Drained_after_socializing'] = label_encoders['Drained_after_socializing'].transform(
            input_data['Drained_after_socializing'])
        
        # Make prediction
        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)
        
        # Prepare result
        personality = 'Extrovert' if prediction[0] == 1 else 'Introvert'
        confidence = round(max(probability[0]) * 100, 2)
        
        # Feature importance (for visualization)
        feature_importance = dict(zip(input_data.columns, model.feature_importances_))
        
        return render_template('result.html', 
                             personality=personality,
                             confidence=confidence,
                             feature_importance=feature_importance)
    
    except Exception as e:
        return render_template('index.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True)