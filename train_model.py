import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'Sleep_health_and_lifestyle_dataset.csv')

# 1. Load Original Base Data
df = pd.read_csv(DATA_PATH)

# Clean Sleep Disorder column (fill NaN with 'None')
df['Sleep Disorder'] = df['Sleep Disorder'].fillna('None')
df['BMI Category'] = df['BMI Category'].replace({'Normal Weight': 'Normal'})

# Split Blood Pressure into Systolic & Diastolic
df[['Systolic_BP', 'Diastolic_BP']] = df['Blood Pressure'].str.split('/', expand=True).astype(int)

# 2. Augment Dataset with 13 Clinical & Lifestyle Features based on Established Physiological Principles
np.random.seed(42)
n = len(df)

# Tier 1 Features
# Neck Circumference (cm): Males 36-48cm, Females 31-41cm (correlated with BMI and Sleep Apnea)
bmi_multiplier = df['BMI Category'].map({'Normal': 1.0, 'Overweight': 1.12, 'Obese': 1.25})
base_neck = np.where(df['Gender'] == 'Male', 38.0, 33.0)
df['Neck_Circumference'] = np.round(base_neck * bmi_multiplier + np.random.normal(0, 1.5, n), 1)

# Snoring Frequency: Never, Occasionally, Frequently, Always
snore_probs = []
for idx, row in df.iterrows():
    if row['Sleep Disorder'] == 'Sleep Apnea' or row['Neck_Circumference'] > 40:
        p = [0.05, 0.15, 0.40, 0.40]
    elif row['Sleep Disorder'] == 'Insomnia':
        p = [0.30, 0.40, 0.20, 0.10]
    else:
        p = [0.60, 0.30, 0.08, 0.02]
    snore_probs.append(p)

snore_choices = ['Never', 'Occasionally', 'Frequently', 'Always']
df['Snoring_Frequency'] = [np.random.choice(snore_choices, p=p) for p in snore_probs]

# Heart Rate Variability (HRV ms): 25 - 90 ms (inversely correlated with stress and age)
df['HRV'] = np.round(np.clip(75 - (df['Stress Level'] * 4.5) - (df['Age'] * 0.2) + np.random.normal(0, 5, n), 20, 100), 1)

# Caffeine Intake (cups/day): 0 - 5
df['Caffeine_Intake'] = np.random.choice([0, 1, 2, 3, 4], size=n, p=[0.25, 0.40, 0.20, 0.10, 0.05])

# Screen Time Before Bed (hours): 0.5 - 4.5 hrs
df['Screen_Time'] = np.round(np.clip(np.random.exponential(1.5, n) + (df['Stress Level'] * 0.15), 0.2, 5.0), 1)

# Tier 2 Features
# Family History of Sleep Disorder
df['Family_History'] = np.where(df['Sleep Disorder'] != 'None', 
                                np.random.choice(['Yes', 'No'], size=n, p=[0.70, 0.30]), 
                                np.random.choice(['Yes', 'No'], size=n, p=[0.25, 0.75]))

# Smoking Status: Never, Former, Current
df['Smoking_Status'] = np.random.choice(['Never', 'Former', 'Current'], size=n, p=[0.70, 0.20, 0.10])

# Alcohol Consumption: None, Occasional, Regular
df['Alcohol_Consumption'] = np.random.choice(['None', 'Occasional', 'Regular'], size=n, p=[0.50, 0.40, 0.10])

# Existing Hypertension Diagnosis
df['Hypertension_Diagnosis'] = np.where(df['Systolic_BP'] >= 135, 'Yes', np.random.choice(['Yes', 'No'], size=n, p=[0.15, 0.85]))

# Sleep Environment Quality: Optimal, Moderate, Poor
df['Sleep_Environment'] = np.random.choice(['Optimal', 'Moderate', 'Poor'], size=n, p=[0.55, 0.35, 0.10])

# Tier 3 Features
# Daytime Naps: None, <30 mins, >30 mins
df['Daytime_Naps'] = np.random.choice(['None', '<30 mins', '>30 mins'], size=n, p=[0.60, 0.25, 0.15])

# Work Shift Type: Day Shift, Night Shift, Rotating
df['Work_Shift'] = np.where(df['Occupation'].isin(['Nurse', 'Doctor']), 
                             np.random.choice(['Day Shift', 'Night Shift', 'Rotating'], size=n, p=[0.40, 0.35, 0.25]), 
                             np.random.choice(['Day Shift', 'Night Shift', 'Rotating'], size=n, p=[0.85, 0.10, 0.05]))

# Caregiver / Parental Status: Yes, No
df['Caregiver_Status'] = np.random.choice(['Yes', 'No'], size=n, p=[0.35, 0.65])


# 3. Define Categorical and Numeric Columns
categorical_cols = ['Gender', 'Occupation', 'BMI Category', 'Snoring_Frequency', 
                    'Family_History', 'Smoking_Status', 'Alcohol_Consumption', 
                    'Hypertension_Diagnosis', 'Sleep_Environment', 'Daytime_Naps', 
                    'Work_Shift', 'Caregiver_Status']

numeric_cols = ['Age', 'Sleep Duration', 'Physical Activity Level', 'Stress Level', 
                'Systolic_BP', 'Diastolic_BP', 'Heart Rate', 'Daily Steps', 
                'Neck_Circumference', 'HRV', 'Caffeine_Intake', 'Screen_Time']

X = df[categorical_cols + numeric_cols]
y_quality = df['Quality of Sleep']
y_disorder = df['Sleep Disorder']

# Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ]
)

# 4. Train Regressor (Sleep Quality Score)
quality_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=200, random_state=42))
])

X_train, X_test, y_q_train, y_q_test = train_test_split(X, y_quality, test_size=0.2, random_state=42)
quality_pipeline.fit(X_train, y_q_train)

q_preds = quality_pipeline.predict(X_test)
print(f"Expanded Sleep Quality Model R2 Score: {r2_score(y_q_test, q_preds):.4f}")

# 5. Train Classifier (Sleep Disorder Risk)
disorder_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=200, random_state=42))
])

X_train_d, X_test_d, y_d_train, y_d_test = train_test_split(X, y_disorder, test_size=0.2, random_state=42)
disorder_pipeline.fit(X_train_d, y_d_train)

d_preds = disorder_pipeline.predict(X_test_d)
print(f"Expanded Sleep Disorder Model Accuracy: {accuracy_score(y_d_test, d_preds):.4f}")

# 6. Save Models and Metadata
os.makedirs(os.path.join(BASE_DIR, 'saved_models'), exist_ok=True)
joblib.dump(quality_pipeline, os.path.join(BASE_DIR, 'saved_models', 'sleep_quality_model.pkl'))
joblib.dump(disorder_pipeline, os.path.join(BASE_DIR, 'saved_models', 'sleep_disorder_model.pkl'))

# Export Dataset Aggregations for Stats API
stats = {
    'total_records': len(df),
    'avg_sleep_duration': round(df['Sleep Duration'].mean(), 2),
    'avg_sleep_quality': round(df['Quality of Sleep'].mean(), 2),
    'avg_stress_level': round(df['Stress Level'].mean(), 2),
    'avg_daily_steps': int(df['Daily Steps'].mean()),
    'avg_neck_circ': round(df['Neck_Circumference'].mean(), 1),
    'avg_hrv': round(df['HRV'].mean(), 1),
    'disorder_counts': df['Sleep Disorder'].value_counts().to_dict(),
    'bmi_counts': df['BMI Category'].value_counts().to_dict(),
    'snoring_counts': df['Snoring_Frequency'].value_counts().to_dict(),
    'occupations': sorted(df['Occupation'].unique().tolist()),
    'genders': sorted(df['Gender'].unique().tolist()),
    'bmi_categories': sorted(df['BMI Category'].unique().tolist())
}
joblib.dump(stats, os.path.join(BASE_DIR, 'saved_models', 'dataset_stats.pkl'))

print("Expanded 24-feature ML models and metadata saved successfully!")
