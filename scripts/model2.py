import numpy as np
import pandas as pd
import os
import joblib, pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from scripts.data_preprocessing import df, output_path

report_path = os.path.join(output_path,"classification_report1.csv")
conf_path = os.path.join(output_path, "confusion_matrix1.csv")

# Defining features and target
target_col = "left"
features_col = [
    "satisfaction_level",
    "promotion_last_5years",
    "Department",
    "salary"
]

# Defining features and target
X = df[features_col]
y = df[target_col]

# Separating categorical & numerical features
categorical_cols = ['Department', 'salary']
numerical_cols = ['satisfaction_level', 'promotion_last_5years']

# Build preprocessing transformer
feature_transformer = ColumnTransformer(transformers = [
    ('categorical_encoder', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols),
    ('numerical_features', 'passthrough', numerical_cols)
])

# Build ML pipeline
attrition_model = Pipeline(steps= [
    ('feature_processing', feature_transformer),
    ('logistic_model', RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42))
])

# Split data into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state=42, stratify = y)

# Train the model
attrition_model.fit(X_train, y_train)

# Make predictions
y_pred = attrition_model.predict(X_test)

# Evaluate the model performance
# Confusion Matrix
cmatrix = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(
    cmatrix,
    index = ['Actual_No', 'Actual_Yes'],
    columns = ['Predicted_No', 'Predicted_Yes']
)
cm_df.to_csv(conf_path)

# Classification Report
report =classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report)
report_df.to_csv(report_path)


# Save the model using joblib
joblib_path = os.path.join(output_path, "random_forest_pipeline_joblib.pkl")
joblib.dump(attrition_model, joblib_path)
print(f"Joblib Model saved at: {joblib_path}")

# Save the model using pickle
pickle_path = os.path.join(output_path, "random_forest_pipeline_pickle.pkl")
with open(pickle_path, "wb") as f:
    pickle.dump(attrition_model, f)
print(f"Pickle Model saved at: {pickle_path}")

print("Model Training and Evaluation Completed Successfully.")