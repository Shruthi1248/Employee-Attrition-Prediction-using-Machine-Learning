import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import math
from sklearn.metrics import confusion_matrix
from scripts.data_preprocessing import df, numerical_col, plot_path
from scripts.model import y_test, y_pred
from scripts.model2 import y_test as y_test1, y_pred as y_pred1


outlier_box_plot_path = os.path.join(plot_path, 'box_plot_outlier.png')
heat_map_path = os.path.join(plot_path, "heat_map.png")
regression_path = os.path.join(plot_path, "regression_line.png")
relation_box_plot = os.path.join(plot_path, "relation_box_plot.png")
bar_plot_path = os.path.join(plot_path, "bar_plot.png")
conf_plot_path = os.path.join(plot_path, "confusion_matrix.png")
conf_plot_path2 = os.path.join(plot_path, "confusion_matrix2.png")
rel_path1 = os.path.join(plot_path, "relation_plots", "satisfaction_vs_hours.png")
rel_path2 = os.path.join(plot_path, "relation_plots", "satisfaction_distribution.png")
rel_path3 = os.path.join(plot_path, "relation_plots","department_effect.png")
rel_path4 = os.path.join(plot_path, "relation_plots", "promotion_counts.png")
left_emp_path = os.path.join(plot_path, "left_employee.png")


# plots
def box_plots(df, numerical_cols):
    num_cols = len(numerical_cols)
    rows = math.ceil(num_cols/3)

    _, axes = plt.subplots(rows, 3, figsize =(15, rows*4))
    axes = axes.flatten()

    for i, column in enumerate(numerical_cols):
        sns.boxplot(x=df[column], ax = axes[i])
        axes[i].set_title(f"Boxplot for {column}")


    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(outlier_box_plot_path)
    plt.close()

def left_employee_relation(df):
    left_emp = df[df.left == 0]
    print(f"Count: {len(left_emp)}")
    data = left_emp[["satisfaction_level", "time_spend_company"]]
    correlation = data["satisfaction_level"].corr(data["time_spend_company"])
    print(f"Correlation: {correlation}")
    plt.hist(left_emp["satisfaction_level"])
    plt.savefig(left_emp_path)
    plt.close()

def corr_heat_map(left_employees):
    cols_analyze = ["satisfaction_level", "average_montly_hours", "number_project","time_spend_company"]
    corr_matrix = left_employees[cols_analyze].corr()

    # Plot heatmap
    plt.figure(figsize=(8,6))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2F")
    plt.savefig(heat_map_path)
    plt.close()

def satisfaction_level(left_employees):
    plt.figure(figsize=(8,6))
    sns.regplot(x="time_spend_company", y="satisfaction_level", data=left_employees)
    plt.title("Satisfaction Level vs Time Spent in Company (Employees who left)")
    plt.savefig(regression_path)
    plt.close()

    sns.boxplot(x="time_spend_company", y = "satisfaction_level", data=left_employees)
    plt.title("Satisfaction Level vs Time Spent in Company (Employees Who Left)")
    plt.savefig(relation_box_plot)
    plt.close()

def plots(df):
    sns.barplot(x="salary", y="left", data=df)
    plt.savefig(bar_plot_path)

def conf_matrix(y_test, y_pred):
    conf_matrix=confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,4))
    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=["Stayed", "Left"], yticklabels=["Stayed", "Left"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.savefig(conf_plot_path)

def conf_matrix2(y_test1, y_pred1):
    conf_matrix=confusion_matrix(y_test1, y_pred1)
    plt.figure(figsize=(6,4))
    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=["Stayed", "Left"], yticklabels=["Stayed", "Left"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.savefig(conf_plot_path2)

def rel_plots(df):
    left_df = df[df["left"] == 1]

    # 1. Scatter Plot
    plt.figure(figsize=(8,6))
    plt.scatter(left_df["satisfaction_level"], left_df["average_montly_hours"], alpha=0.5)
    plt.title("Satisfaction Level vs Average Monthly Hours (Employees Who Left)")
    plt.xlabel("Satisfaction Level")
    plt.ylabel("Average Monthly Hours")
    plt.savefig(rel_path1)
    plt.close()

    # 2. Histogram
    plt.figure(figsize=(8,6))
    plt.hist(left_df["satisfaction_level"], bins = 30, color="skyblue", edgecolor = "black")
    plt.title("Distribution of Satisfaction Level ()Employees Who Left")
    plt.xlabel("Satisfaction Level")
    plt.ylabel("Average Monthly Hours")
    plt.savefig(rel_path2)
    plt.close()

    # 3. Department Bar Chart
    dept_counts = left_df["Department"].value_counts()
    plt.figure(figsize=(8,6))
    dept_counts.plot(kind="bar", color="orange")
    plt.xlabel("Department")
    plt.ylabel("Count")
    plt.savefig(rel_path3)
    plt.close()

    # 4. Promotion Bar Chart
    promotion_counts = left_df["promotion_last_5years"].value_counts()
    plt.figure(figsize=(6,4))
    promotion_counts.plot(kind="bar", color ="green")
    plt.title("Employees who Left by Promotion in Last 5 Years")
    plt.savefig(rel_path4)
    plt.close()


box_plots(df, numerical_col)
left_employee_relation(df)
plots(df)
conf_matrix(y_test, y_pred)
conf_matrix2(y_test1, y_pred1)
rel_plots(df)