"""
Scenario: A hospital wants an AI system to predict patient readmission risk within 30 days of discharge.
"""

# ==============================
# 1. Define problem, objectives, and stakeholders
# ==============================

"""
Problem:
Predict whether a patient will be readmitted within 30 days after discharge.

Objectives:
- Improve patient outcomes by identifying high-risk patients.
- Reduce hospital readmission rates and associated costs.
- Support clinical decision-making with explainable AI.

Stakeholders:
- Hospital administration (cost efficiency)
- Clinicians and nurses (better patient care)
- Data scientists / IT team (model development)
- Patients (beneficiaries of improved care)
"""

# ==============================
# 2. Data sources, ethical concerns, preprocessing pipeline
# ==============================

"""
Potential data sources:
- Electronic Health Records (EHRs): diagnosis codes, procedures, lab results, vitals.
- Demographic data: age, gender, ethnicity.
- Socioeconomic data: insurance type, income bracket.
- Hospital data: length of stay, discharge notes.

Ethical concerns:
1. Patient Privacy — Ensuring HIPAA compliance and secure data storage.
2. Algorithmic Bias — Preventing model bias against certain demographic groups.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score

# Example mock data
data = {
    'age': [45, 70, 30, 80, 55, 60, 40, 75],
    'gender': ['M', 'F', 'M', 'F', 'F', 'M', 'F', 'M'],
    'length_of_stay': [5, 10, 3, 12, 7, 9, 4, 11],
    'num_lab_procedures': [40, 60, 30, 70, 50, 55, 35, 65],
    'readmitted_30days': [0, 1, 0, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

# Split features and target
X = df.drop('readmitted_30days', axis=1)
y = df['readmitted_30days']

# Preprocessing pipeline
numeric_features = ['age', 'length_of_stay', 'num_lab_procedures']
categorical_features = ['gender']

numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('encoder', OneHotEncoder(drop='first'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# ==============================
# 3. Model selection, justification, evaluation
# ==============================

"""
Model choice: Logistic Regression
Justification:
- Interpretable and widely used in healthcare.
- Handles binary classification well.
- Easy to calibrate for probability outputs.

We’ll create a confusion matrix and compute precision/recall on hypothetical results.
"""

# Model pipeline
model = Pipeline(steps=[('preprocessor', preprocessor),
                        ('classifier', LogisticRegression())])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model.fit(X_train, y_train)

# Hypothetical predictions
y_pred = np.array([0, 1, 0])  # simulated model predictions
y_true = np.array([0, 1, 1])  # actual labels

# Confusion matrix and metrics
cm = confusion_matrix(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)

print("Confusion Matrix:\n", cm)
print("Precision:", precision)
print("Recall:", recall)

# ==============================
# 4. Integration and Compliance
# ==============================

"""
Integration steps:
1. Deploy model as an API endpoint connected to hospital EHR systems.
2. Integrate prediction outputs into clinician dashboards (e.g., flag high-risk patients).
3. Implement continuous model monitoring for accuracy drift.
4. Regularly retrain with new data.

Ensuring Compliance (HIPAA, etc.):
- Encrypt all PHI (Protected Health Information) at rest and in transit.
- Use de-identified datasets for model training.
- Implement access controls and audit logs.
- Ensure vendor contracts include Business Associate Agreements (BAAs).
"""

# ==============================
# 5. Addressing Overfitting
# ==============================

"""
Method to prevent overfitting:
- Apply Regularization (e.g., L2 in Logistic Regression).
Alternative methods include cross-validation, dropout (for neural nets), or increasing data size.
"""

# Example of using regularization in Logistic Regression
regularized_model = LogisticRegression(C=0.5, penalty='l2')  # stronger regularization