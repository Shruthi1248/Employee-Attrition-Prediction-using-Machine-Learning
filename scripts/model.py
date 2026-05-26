# Importing the packages and libraries
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
from scripts.data_preprocessing import df,output_path

report_path = os.path.join(output_path, 'classification_report.csv')
conf_path = os.path.join(output_path, 'confusion_matrix.csv')

# Defining features and target
target_col = 'left'
feature_cols = [
    "satisfaction_level",
    "promotion_last_5years",
    "Department",
    "salary"
]

X = df[feature_cols]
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
    ('logistic_model', LogisticRegression(max_iter=1000))
])

# Split data into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state=42, stratify = y)

# Train the model
attrition_model.fit(X_train, y_train)

# Make predictions
y_pred = attrition_model.predict(X_test)

# Evaluate model performance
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

print("Model Training and Evaluation Completed Successfully.")