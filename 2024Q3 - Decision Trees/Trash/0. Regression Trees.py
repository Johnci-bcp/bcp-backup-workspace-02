# Databricks notebook source
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
 
def squared_error(y_true, y_pred):
    """
    Calculate the Squared Error between true and predicted values.
 
    Parameters:
    - y_true (array-like): Array of true target values.
    - y_pred (array-like): Array of predicted values.
 
    Returns:
    - squared_error (float): Squared Error between true and predicted values.
    """
    return np.mean((y_true - y_pred) ** 2)
 
def calculate_squared_error_loss_and_plot(df, variable, target, num_bins=10):
    """
    Calculate the squared error loss function for different cut points of a given variable and generate plots for these calculations.
 
    Parameters:
    - df (DataFrame): Pandas DataFrame containing the dataset.
    - variable (str): The name of the variable to evaluate.
    - target (str): The name of the target variable.
    - num_bins (int, optional): Number of bins to divide the variable into. Default is 10.
 
    Returns:
    - min_loss (float): The minimum squared error loss value across all cut points.
    - suggested_cut (float): The optimal cut point that yields the minimum loss.
    - cut_points (array): Array of cut points used.
    - losses (list): List of squared error loss values corresponding to each cut point.
    - left_counts (list): List of counts of samples to the left of each cut point.
    - right_counts (list): List of counts of samples to the right of each cut point.
    - left_means (list): List of mean target values for samples to the left of each cut point.
    - right_means (list): List of mean target values for samples to the right of each cut point.
    - missing_count (int): Number of missing values in the variable.
    - missing_target_mean (float): Mean target value for missing values.
    - total_count (int): Total number of observations.
    - total_target_mean (float): Mean target value for all observations.
    """
    # Handle missing values
    df_clean = df.dropna(subset=[variable])
    missing_count = df[variable].isna().sum()
    missing_target_mean = df[target][df[variable].isna()].mean()
    cut_points = np.percentile(df_clean[variable], np.linspace(0, 100, num_bins + 1))[1:-1]  # Exclude min and max
 
    losses = []
    left_counts = []
    right_counts = []
    left_means = []
    right_means = []
 
    y_true = df_clean[target].values
 
    for threshold in cut_points:
        mask = df_clean[variable] <= threshold
        left_count = np.sum(mask)
        right_count = len(y_true) - left_count
 
        if left_count > 0:
            left_mean = y_true[mask].mean()
            left_pred = np.full_like(y_true[mask], left_mean, dtype=np.float64)
            mse_left = squared_error(y_true[mask], left_pred)
        else:
            mse_left = 0
 
        if right_count > 0:
            right_mean = y_true[~mask].mean()
            right_pred = np.full_like(y_true[~mask], right_mean, dtype=np.float64)
            mse_right = squared_error(y_true[~mask], right_pred)
        else:
            mse_right = 0
 
        proportion_left = left_count / len(y_true)
        proportion_right = right_count / len(y_true)
 
        weighted_mse = (proportion_left * mse_left) + (proportion_right * mse_right)
        losses.append(weighted_mse)
        left_counts.append(left_count)
        right_counts.append(right_count)
        left_means.append(left_mean)
        right_means.append(right_mean)
 
    min_loss_index = np.argmin(losses)
    suggested_cut = cut_points[min_loss_index]
 
    # Total data metrics
    total_count = len(df)
    total_target_mean = df[target].mean()
 
    return (min(losses), suggested_cut, cut_points, losses, left_counts, right_counts, left_means, right_means,
            missing_count, missing_target_mean, total_count, total_target_mean)
 
def plot_best_regression_variable(df, variables, target, num_bins=10):
    """
    Evaluate multiple variables to determine which provides the best split based on the squared error loss function.
    Plots the squared error loss function for the variable with the best cut.
 
    Parameters:
    - df (DataFrame): Pandas DataFrame containing the dataset.
    - variables (list of str): List of variable names to evaluate.
    - target (str): The name of the target variable.
    - num_bins (int, optional): Number of bins to divide each variable into. Default is 10.
 
    Returns:
    - results_df (DataFrame): DataFrame containing results for all variables evaluated, including:
        - 'Variable': The name of the variable.
        - 'Min Loss Function': The minimum squared error loss function value.
        - 'Suggested Cut': The optimal cut point for that variable.
        - 'Left Count': Number of samples to the left of the suggested cut.
        - 'Right Count': Number of samples to the right of the suggested cut.
        - 'Left Mean': Mean target value to the left of the suggested cut.
        - 'Right Mean': Mean target value to the right of the suggested cut.
        - 'Missing Count': Number of missing values in the variable.
        - 'Missing Target Mean': Mean target value for missing values.
        - 'Total Count': Total number of observations.
        - 'Total Target Mean': Mean target value for all observations.
    """
    results = []
 
    for var in variables:
        (min_loss, suggested_cut, cut_points, losses, left_counts, right_counts, left_means, right_means,
         missing_count, missing_target_mean, total_count, total_target_mean) = calculate_squared_error_loss_and_plot(df, var, target, num_bins)
        results.append({
            'Variable': var,
            'Min Loss Function': min_loss,
            'Suggested Cut': suggested_cut,
            'Left Count': left_counts[np.argmin(losses)],
            'Right Count': right_counts[np.argmin(losses)],
            'Left Mean': left_means[np.argmin(losses)],
            'Right Mean': right_means[np.argmin(losses)],
            'Missing Count': missing_count,
            'Missing Target Mean': missing_target_mean,
            'Total Count': total_count,
            'Total Target Mean': total_target_mean
        })
 
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by='Min Loss Function')  # Sort by Min Loss Function in ascending order
 
    # Identify the best variable
    best_variable = results_df.loc[results_df['Min Loss Function'].idxmin()]
 
    best_var = best_variable['Variable']
    _, suggested_cut, cut_points, losses, _, _, _, _, _, _, _, _ = calculate_squared_error_loss_and_plot(df, best_var, target, num_bins)
 
    # Plot the squared error loss function for the best variable
    plt.figure(figsize=(8, 4))
    plt.plot(cut_points, losses, marker='o', linestyle='-', color='b', label='Loss Function')
    plt.axvline(x=suggested_cut, color='r', linestyle='--', label='Suggested Cut')
    plt.xlabel(f'Percentiles of {best_var}', fontsize=10)
    plt.ylabel('Loss Function (Squared Error)', fontsize=10)
    plt.title(f'Loss Function vs Percentiles of {best_var} for {target}', fontsize=12)
    plt.legend(fontsize=9)
    plt.grid(True)
    plt.tight_layout()
    plt.show()
 
    return results_df

# COMMAND ----------

import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_segmentacionpyme_vu.hm_segmentooriginacionpyme')
df.display()

# COMMAND ----------

df_mvp2 = pd.read_csv('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD MVP2/HM_FLUJOS_fad_mvp2.csv')
df_mvp2.display()

# COMMAND ----------

# Define the variables to test
variables = ['rat_pas_act_meanprev6_ant_per_med', 'mtoprincipalsol_rat_avg6_avg12_zn_pastrx_med', 'mtosaldopromediovigsol_1000_countprev12_ant_per_deu90k_med', 'mtocuotapresunta_meanprev12_seg_ratio']

# Get results and plot with the desired number of bins
num_bins = 50  # You can adjust the number of bins here
results_df = plot_best_regression_variable(df_mvp2, variables, 'fad', num_bins)
results_df

# COMMAND ----------

# MAGIC %md
# MAGIC ## Regression Decision Tree

# COMMAND ----------


