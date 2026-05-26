# Importing the packages and libraries
import os
import pandas as pd
import numpy as np

# Paths Declarations
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
data_path = os.path.join(project_root, "datasets","HR_comma_sep.csv")
output_path = os.path.join(project_root, "output")
plot_path = os.path.join(project_root, "plots")

# Outputs and Plots paths
info_path = os.path.join(output_path,"dataset_info.csv")
description_path = os.path.join(output_path,"description.csv" )
duplicates_path = os.path.join(output_path, "duplicates.csv")
outlier_path = os.path.join(output_path, "outlier.csv")

# Loading the dataset
def load_employee_data(data_path):
    df = pd.read_csv(data_path)
    return df

# Dataset overview
def dataset_overview(df, info_path):
    overview = pd.DataFrame({
        "Column" : df.columns,
        "Data Type" : df.dtypes.astype(str),
        "Non-Null Values" : df.notnull().sum()
    })

    overview.to_csv(os.path.join(output_path, "dataset_info.csv"), index=False)
    df.describe().T.to_csv(os.path.join(output_path, "dataset_summary.csv"))

    print("Dataset rows:", df.shape[0])
    print("Dataset columns:", df.shape[1])

# Missing value Validation
def validate_missing_data(df):
    missing_report = df.isnull().sum()

    if missing_report.sum() == 0:
        print("No Missing Values detected")

    else:
        print("Missing Values found")
        print(missing_report[missing_report>0])

# Duplicate Row Handling
def remove_duplicates(df):
    duplicate_records = df[df.duplicated()]
    duplicate_records.to_csv(os.path.join(output_path, "duplicate_records.csv"), index=False)

    print("Duplicates removed:", len(duplicate_records))
    return df.drop_duplicates()

# Outlier analysis
def analyze_outliers(df):
    numerical_col  = df.select_dtypes(include=[np.number]).columns
    numerical_cols = numerical_col[:-3]

    outlier_summary = []

    for feature in numerical_col :
        Q1 = df[feature].quantile(0.25)
        Q3 = df[feature].quantile(0.75)
        IQR = Q3 -Q1

        lower_bound = Q1 - 1.5*IQR
        upper_bound = Q3 + 1.5*IQR

        outliers = df[
                    (df[feature] < lower_bound) |
                    (df[feature] > upper_bound)
                    ].shape[0]
        
        outlier_summary.append({
            'Column': feature,
            'Q1': Q1,
            'Q3': Q3,
            'IQR': IQR,
            'Lower_Bound': lower_bound,
            'Upper_Bound': upper_bound,
            'Outlier_Count': outliers,
            'Outlier_Percentage': outliers/len(df)*100
        })

    pd.DataFrame(outlier_summary).to_csv(os.path.join(output_path, "outlier_analysis.csv"),index=False)

# Encode categorical features
def transform_categorical_features(df):
    encoded_df = pd.get_dummies(
        df, columns = ['department', 'salary'],
        drop_first = True
    )
    return encoded_df


# Global Variables
df = load_employee_data(data_path)
numerical_col = df.select_dtypes(include=[np.number]).columns.tolist()

# Script execution
if __name__ == '__main__':
    load_employee_data(data_path)
    dataset_overview(df, info_path)
    validate_missing_data(df)
    remove_duplicates(df)
    analyze_outliers(df)