import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'saved_models')

app = Flask(__name__)
CORS(app)

quality_model = None
disorder_model = None
stats_data = None

def load_resources():
    global quality_model, disorder_model, stats_data
    quality_path = os.path.join(MODELS_DIR, 'sleep_quality_model.pkl')
    disorder_path = os.path.join(MODELS_DIR, 'sleep_disorder_model.pkl')
    stats_path = os.path.join(MODELS_DIR, 'dataset_stats.pkl')
    
    if os.path.exists(quality_path):
        quality_model = joblib.load(quality_path)
    if os.path.exists(disorder_path):
        disorder_model = joblib.load(disorder_path)
    if os.path.exists(stats_path):
        stats_data = joblib.load(stats_path)

load_resources()

def generate_recommendations(inputs, quality_score, disorder):
    recs = []
    
    # 1. Overall Sleep Quality Rating
    if quality_score >= 8.0:
        recs.append({"type": "success", "title": "Excellent Sleep Architecture", "text": "Your physiological, clinical, and lifestyle markers indicate optimal sleep continuity."})
    elif quality_score >= 6.0:
        recs.append({"type": "info", "title": "Moderate Sleep Quality", "text": "Your sleep score is fair, but adjusting sleep hygiene, caffeine timing, or screen usage can improve deep NREM sleep."})
    else:
        recs.append({"type": "warning", "title": "Impaired Sleep Quality", "text": "Low sleep score detected. Disrupted sleep architecture can negatively affect cognitive recovery and metabolic health."})

    # 2. STOP-BANG & Sleep Apnea Airway Screening
    neck_circ = inputs.get('neck_circumference', 38.0)
    snoring = inputs.get('snoring_frequency', 'Never')
    gender = inputs.get('gender', 'Male')
    bmi = inputs.get('bmi_category', 'Normal')
    hypertension = inputs.get('hypertension_diagnosis', 'No')

    is_high_neck = (gender == 'Male' and neck_circ >= 43.0) or (gender == 'Female' and neck_circ >= 38.0)
    is_frequent_snore = snoring in ['Frequently', 'Always']

    if disorder == "Sleep Apnea" or (is_high_neck and is_frequent_snore):
        recs.append({
            "type": "alert", 
            "title": "STOP-BANG Clinical Airway Alert (Sleep Apnea Risk)", 
            "text": f"Neck Circumference ({neck_circ} cm) combined with {snoring.lower()} snoring suggests upper airway narrowing. A Polysomnography (PSG) sleep study is recommended."
        })
    elif disorder == "Insomnia":
        recs.append({
            "type": "alert", 
            "title": "Insomnia Disorder Pattern", 
            "text": "Elevated insomnia risk detected. Prioritize Cognitive Behavioral Therapy for Insomnia (CBT-I), strict sleep window control, and avoiding stimulants."
        })

    # 3. Clinical & Physiological Markers (HRV & BP)
    hrv = inputs.get('hrv', 55.0)
    sys_bp = inputs.get('systolic_bp', 120)
    
    if hrv < 35.0:
        recs.append({
            "type": "warning", 
            "title": "Low Heart Rate Variability (HRV)", 
            "text": f"HRV is low ({hrv} ms), reflecting sustained sympathetic nervous system activation. Parasympathetic recovery practices (breathwork, meditation) are recommended."
        })

    if sys_bp >= 130 or hypertension == 'Yes':
        recs.append({
            "type": "warning", 
            "title": "Vascular Risk Marker (Hypertension)", 
            "text": "Elevated blood pressure is strongly bidirectionally linked with sleep apnea and nocturnal hypoxemia. Cardiovascular management is advised."
        })

    # 4. Behavioral & Lifestyle Factors (Caffeine, Screen Time, Alcohol, Smoking)
    caffeine = inputs.get('caffeine_intake', 1)
    screen_time = inputs.get('screen_time', 1.0)
    alcohol = inputs.get('alcohol_consumption', 'None')
    smoking = inputs.get('smoking_status', 'Never')

    if caffeine >= 3:
        recs.append({
            "type": "info", 
            "title": "High Caffeine Intake", 
            "text": f"Consuming {caffeine} cups/day blocks adenosine receptors. Limit caffeine consumption to before 12:00 PM to protect slow-wave sleep."
        })

    if screen_time >= 2.0:
        recs.append({
            "type": "info", 
            "title": "Blue Light & Melatonin Suppression", 
            "text": f"Logging {screen_time} hrs of screen time before bed suppresses melatonin production. Use blue-light filters or turn off screens 60 mins before sleep."
        })

    if alcohol == 'Regular':
        recs.append({
            "type": "warning", 
            "title": "Alcohol-Induced REM Fragmentation", 
            "text": "Regular alcohol consumption disrupts second-half REM sleep cycles and relaxes upper airway muscles, worsening snoring."
        })

    if smoking == 'Current':
        recs.append({
            "type": "warning", 
            "title": "Airway Inflammation (Smoking)", 
            "text": "Nicotine is a stimulant that causes nocturnal withdrawal and upper respiratory tract inflammation."
        })

    # 5. Circadian & Environment
    shift = inputs.get('work_shift', 'Day Shift')
    env = inputs.get('sleep_environment', 'Optimal')

    if shift in ['Night Shift', 'Rotating']:
        recs.append({
            "type": "info", 
            "title": "Circadian Shift Work Strain", 
            "text": f"{shift} causes circadian phase alignment conflict. Utilize blackout curtains and light therapy to stabilize your circadian clock."
        })

    if env == 'Poor':
        recs.append({
            "type": "info", 
            "title": "Sleep Environment Optimization", 
            "text": "Optimize ambient room conditions: maintain darkness, reduce noise with white noise, and keep room temperature around 18-20°C (65-68°F)."
        })

    return recs

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy",
        "models_loaded": quality_model is not None and disorder_model is not None,
        "features_count": 24,
        "backend": "Flask REST API"
    })

@app.route('/api/stats', methods=['GET'])
def get_stats():
    if stats_data is None:
        load_resources()
    if stats_data is None:
        return jsonify({"error": "Models/Stats not loaded"}), 500
    return jsonify(stats_data)

@app.route('/api/predict', methods=['POST'])
def predict():
    if quality_model is None or disorder_model is None:
        load_resources()
        if quality_model is None or disorder_model is None:
            return jsonify({"error": "ML models are not loaded"}), 500

    try:
        data = request.json or {}

        # Construct 24-feature DataFrame matching trained schema
        input_df = pd.DataFrame([{
            'Gender': data.get('gender', 'Male'),
            'Occupation': data.get('occupation', 'Software Engineer'),
            'BMI Category': data.get('bmi_category', 'Normal'),
            'Snoring_Frequency': data.get('snoring_frequency', 'Never'),
            'Family_History': data.get('family_history', 'No'),
            'Smoking_Status': data.get('smoking_status', 'Never'),
            'Alcohol_Consumption': data.get('alcohol_consumption', 'None'),
            'Hypertension_Diagnosis': data.get('hypertension_diagnosis', 'No'),
            'Sleep_Environment': data.get('sleep_environment', 'Optimal'),
            'Daytime_Naps': data.get('daytime_naps', 'None'),
            'Work_Shift': data.get('work_shift', 'Day Shift'),
            'Caregiver_Status': data.get('caregiver_status', 'No'),
            'Age': float(data.get('age', 30)),
            'Sleep Duration': float(data.get('sleep_duration', 7.5)),
            'Physical Activity Level': float(data.get('physical_activity', 60)),
            'Stress Level': float(data.get('stress_level', 5)),
            'Systolic_BP': int(data.get('systolic_bp', 120)),
            'Diastolic_BP': int(data.get('diastolic_bp', 80)),
            'Heart Rate': float(data.get('heart_rate', 70)),
            'Daily Steps': int(data.get('daily_steps', 8000)),
            'Neck_Circumference': float(data.get('neck_circumference', 38.0)),
            'HRV': float(data.get('hrv', 55.0)),
            'Caffeine_Intake': int(data.get('caffeine_intake', 1)),
            'Screen_Time': float(data.get('screen_time', 1.0))
        }])

        # Predict Quality (Regressor)
        predicted_quality = float(quality_model.predict(input_df)[0])
        predicted_quality_clamped = max(1.0, min(10.0, round(predicted_quality, 2)))

        # Predict Disorder (Classifier)
        predicted_disorder = str(disorder_model.predict(input_df)[0])

        # Get Probabilities
        disorder_probs = {}
        if hasattr(disorder_model, 'predict_proba'):
            classes = disorder_model.classes_
            probs = disorder_model.predict_proba(input_df)[0]
            disorder_probs = {c: round(float(p) * 100, 1) for c, p in zip(classes, probs)}

        # Recommendations
        recommendations = generate_recommendations(data, predicted_quality_clamped, predicted_disorder)

        return jsonify({
            "predicted_quality": predicted_quality_clamped,
            "predicted_disorder": predicted_disorder,
            "disorder_probabilities": disorder_probs,
            "recommendations": recommendations,
            "input_echo": data
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("Starting Expanded 24-Feature Flask Sleep Prediction API Server on http://localhost:5000...")
    app.run(host='0.0.0.0', port=5000, debug=True)
