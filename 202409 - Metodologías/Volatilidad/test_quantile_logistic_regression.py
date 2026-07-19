# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/jcaballerot@bcp.com.pe/bcp-coemmgr-monitoring/'))
from utils import *
from write_to_storage import *

# COMMAND ----------


df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_harvest_alpha_top_comb_punctuated_drivers_leveled_recalculated')
 

# COMMAND ----------

alpha = df.filter(((F.col('PRODUCTO0_SEGUIMIENTO') == 'ALPHA') | (F.col('FLG_REENGANCHE') == 1)) &
                                 (F.col('SEGMENTO_INFO_NEW').isin(['RCC y Pasivos/Abonos', 'Activos BCP Pyme y Pasivos/Abonos'])) &
                                 (F.col('CLUSTER') == 'TOP') &
                                 (F.col('FLG_FEN') == 0) &
                                 (F.col('FLG_FRAUDE') == 0) &
                                 (F.col('FLG_REACTIVA') == 0) &
                                 (F.col('FLG_CRED_AGENTES') == 0) &
                                 (F.col('DEF_60_BLOQ_REF_0') == 0) &
                                 (F.col('TIPCLI') != 'CF') &
                                 (F.coalesce(F.col('VENTA_DISPONIBLE'), F.lit(0)) <= 90000) &
                                 (F.coalesce(F.col('DEUDA_PYMECONS_TOTAL_meanPrev12'), F.lit(0)) <= 90000) &
                                 (F.coalesce(F.col('MTOSALDOPROMEDIOVIGSOL_meanPrev12'), F.lit(0)) <= 90000))

# COMMAND ----------

alpha.groupby('CODMES_PROD').count().sort('CODMES_PROD').toPandas()

# COMMAND ----------

alpha = alpha.filter(F.col('CODMES_PROD').between(202205, 202304))

# COMMAND ----------

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
 
def plot_calibration(X, y, bins=10, label='Average Calibration', secondary_series=None, secondary_labels=None, x_max=None, y_max=None):
    """
    Generates a calibration plot using the original predicted probabilities (PD) without adjustments.
    Supports plotting multiple calibration curves for secondary series on the same plot.
 
    Parameters:
    -----------
    X : np.array or pd.Series
        Vector of predicted probabilities (values between 0 and 1) for the primary series.
    y : np.array or pd.Series
        Vector of target values (0 or 1).
    bins : int, optional
        Number of bins to group the probabilities (default is 10).
    label : str, optional
        Label for the primary calibration curve in the plot (default is 'Average Calibration').
    secondary_series : list of np.array or pd.Series, optional
        List of secondary series of predicted probabilities to include in the plot.
    secondary_labels : list of str, optional
        Labels for each secondary calibration curve in the plot.
    x_max : float, optional
        Maximum value for the X-axis (default is None, which sets automatically based on data).
    y_max : float, optional
        Maximum value for the Y-axis (default is None, which sets automatically based on data).
 
    Returns:
    --------
    None
        Displays a calibration plot.
    """
    # Convert to NumPy arrays if they are Pandas Series
    if isinstance(X, pd.Series):
        X = X.values
    if isinstance(y, pd.Series):
        y = y.values
 
    # Create DataFrame to group the data
    df = pd.DataFrame({'Probabilities': X, 'Target': y})
 
    # Define bins based on percentiles of the primary series X
    df['Prob_Bin'] = pd.qcut(df['Probabilities'], q=bins, labels=False, duplicates='drop')
 
    # Calculate the average predicted probabilities and the ratio of targets in each bin for the primary series
    calibration_data = df.groupby('Prob_Bin').agg(
        Avg_Prob=('Probabilities', 'mean'),
        Ratio_Targets=('Target', 'mean')
    ).reset_index()
 
    # Plot the calibration curve for the primary series
    plt.figure(figsize=(10, 6))
    sns.lineplot(x=calibration_data['Avg_Prob'], y=calibration_data['Ratio_Targets'],
                 marker='o', label=label)
 
    # Process secondary series if any
    if secondary_series is not None:
        # Ensure secondary_series is a list
        if not isinstance(secondary_series, list):
            secondary_series = [secondary_series]
        # Ensure secondary_labels is provided and has the correct length
        if secondary_labels is None:
            secondary_labels = [f'Secondary Calibration {i+1}' for i in range(len(secondary_series))]
        elif len(secondary_labels) != len(secondary_series):
            raise ValueError("The number of secondary_labels must match the number of secondary_series.")
 
        # For each secondary series
        for idx, (sec_series, sec_label) in enumerate(zip(secondary_series, secondary_labels)):
            if isinstance(sec_series, pd.Series):
                sec_series = sec_series.values
            # Add secondary series to the DataFrame
            df[f'Secondary_Probabilities_{idx}'] = sec_series
            # Calculate average predicted probabilities per bin using the same bins as the primary series
            sec_calibration_data = df.groupby('Prob_Bin').agg(
                Avg_Prob=(f'Secondary_Probabilities_{idx}', 'mean')
            ).reset_index()
            # Merge with Ratio_Targets from the primary series
            sec_calibration_data = sec_calibration_data.merge(
                calibration_data[['Prob_Bin', 'Ratio_Targets']], on='Prob_Bin'
            )
            # Plot the calibration curve for the secondary series
            sns.lineplot(x=sec_calibration_data['Avg_Prob'], y=sec_calibration_data['Ratio_Targets'],
                         marker='o', label=sec_label)
 
    # Plot the perfect calibration line
    # Determine the limits for the calibration line
    if x_max is not None and y_max is not None:
        plt.plot([0, x_max], [0, y_max], linestyle='--', color='gray', label='Perfect Calibration')
    else:
        max_limit = max(calibration_data['Avg_Prob'].max(), calibration_data['Ratio_Targets'].max())
        plt.plot([0, max_limit], [0, max_limit], linestyle='--', color='gray', label='Perfect Calibration')
 
    # Set axis limits if specified
    if x_max is not None:
        plt.xlim(0, x_max)
    if y_max is not None:
        plt.ylim(0, y_max)
 
    plt.title('Calibration Curve')
    plt.xlabel('Average Predicted Probability (PD)')
    plt.ylabel('Ratio of Real Targets')
    plt.grid(True)
    plt.legend()
    plt.show()

# COMMAND ----------

X_train = alpha.toPandas()

# COMMAND ----------

 
plot_calibration(X_train['PD12_GRANULAR_AJUSTE'], X_train['DEF_60_BLOQ_REF_12'],  bins=20, label = 'PD12_GRANULAR_AJUSTE')
                 

# COMMAND ----------

 
# plot_calibration(X_train['DEF_60_BLOQ_REF_12'], X_train['PD12_GRANULAR_AJUSTE'], 
#                  X_train['PD12_GRANULAR'],  bins=10, labels = ['PD12_GRANULAR_AJUSTE', 'PD12_GRANULAR'])

plot_calibration(X_train['PD12_GRANULAR_AJUSTE'], X_train['DEF_60_BLOQ_REF_12'], 
                 bins=10, label='PD12_GRANULAR_AJUSTE', 
                 secondary_series=[X_train.PD12_GRANULAR], 
                 secondary_labels=['PD12_GRANULAR'])


# COMMAND ----------

import numpy as np
from scipy.optimize import minimize
 
def asymmetric_logistic_loss(weights, X, y, tau):
    """
    Asymmetric logistic loss function for quantile-based logistic regression.
 
    Parameters:
    ----------
    weights : np.array
        Coefficients of the logistic model, including the intercept.
    X : np.array
        Input feature matrix with an added bias term (ones column for intercept).
    y : np.array
        Binary target vector (0 or 1).
    tau : float
        Quantile parameter (between 0 and 1).
 
    Returns:
    -------
    loss : float
        The asymmetric logistic loss.
    """
    # Compute linear combination
    z = np.dot(X, weights)
    # Compute predicted probabilities using the sigmoid function
    y_pred = 1 / (1 + np.exp(-z))
 
    # Clip probabilities to avoid numerical issues
    y_pred = np.clip(y_pred, 1e-8, 1 - 1e-8)
 
    # Compute asymmetric logistic loss
    loss = -np.mean(
        tau * y * np.log(y_pred) + (1 - tau) * (1 - y) * np.log(1 - y_pred)
    )
    return loss
 
def train_asymmetric_logistic(X, y, tau):
    """
    Trains a quantile-based logistic regression model using asymmetric logistic loss.
 
    Parameters:
    ----------
    X : np.array
        Input feature matrix. Should be a 1D array or 2D array with shape (n_samples, n_features).
    y : np.array
        Binary target vector (0 or 1).
    tau : float
        Quantile parameter (between 0 and 1).
 
    Returns:
    -------
    weights : np.array
        Optimized weights of the logistic model, including the intercept.
    """
    # Ensure X is a 2D column vector
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    elif X.shape[1] != 1:
        raise ValueError("X should have only one feature (one column)")
 
    # Add intercept term by adding a column of ones
    X_with_intercept = np.hstack((np.ones((X.shape[0], 1)), X))
    # Initialize weights (including intercept)
    initial_weights = np.zeros(X_with_intercept.shape[1])
 
    # Optimize the asymmetric logistic loss function
    result = minimize(
        asymmetric_logistic_loss,
        initial_weights,
        args=(X_with_intercept, y, tau),
        method='BFGS',
        options={'maxiter': 10000}
    )
    return result.x  # Returns the optimized weights
 
def predict_logistic(X, weights):
    """
    Predicts probabilities using a trained logistic regression model with intercept.
 
    Parameters:
    ----------
    X : np.array
        Input feature matrix.
    weights : np.array
        Trained weights of the logistic model, including the intercept.
 
    Returns:
    -------
    y_pred : np.array
        Predicted probabilities.
    """
    # Ensure X is a 2D column vector
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    elif X.shape[1] != 1:
        raise ValueError("X should have only one feature (one column)")
 
    # Add intercept term by adding a column of ones
    X_with_intercept = np.hstack((np.ones((X.shape[0], 1)), X))
    z = np.dot(X_with_intercept, weights)
    return 1 / (1 + np.exp(-z))  # Sigmoid function
 
# Example usage:
# Suppose X and y are defined, and you want to train the model for a specific quantile tau.
# For example, to train for the 75th percentile (tau = 0.75):
# tau = 0.75
# weights = train_asymmetric_logistic(X, y, tau)
# probabilities = predict_logistic(X, weights)

# COMMAND ----------



# COMMAND ----------

train_asymmetric_logistic(X_train[['PD12_GRANULAR_AJUSTE']], X_train['DEF_60_BLOQ_REF_12'], 0.388)

# COMMAND ----------

train_asymmetric_logistic(X_train[['PD12_GRANULAR_AJUSTE']], X_train['DEF_60_BLOQ_REF_12'], 0.615)

# COMMAND ----------

X_train['y_quantile_25'] = predict_logistic(X_train[['PD12_GRANULAR_AJUSTE']], train_asymmetric_logistic(X_train[['PD12_GRANULAR_AJUSTE']], X_train['DEF_60_BLOQ_REF_12'], 0.388))
X_train['y_quantile_50'] = predict_logistic(X_train[['PD12_GRANULAR_AJUSTE']], train_asymmetric_logistic(X_train[['PD12_GRANULAR_AJUSTE']], X_train['DEF_60_BLOQ_REF_12'], 0.505))
X_train['y_quantile_75'] = predict_logistic(X_train[['PD12_GRANULAR_AJUSTE']], train_asymmetric_logistic(X_train[['PD12_GRANULAR_AJUSTE']], X_train['DEF_60_BLOQ_REF_12'], 0.615))

X_train[['PD12_GRANULAR_AJUSTE', 'y_quantile_25', 'y_quantile_50', 'y_quantile_75', 'DEF_60_BLOQ_REF_12']].describe()

# COMMAND ----------

X_train[['PD12_GRANULAR_AJUSTE', 'y_quantile_25', 'y_quantile_50', 'y_quantile_75']].sort_values(by='PD12_GRANULAR_AJUSTE')

# COMMAND ----------

import pandas as pd
import string
 
def assign_segments(df, column, segments):
    """
    Assigns each value in a specified column of a DataFrame to a segment based on provided intervals,
    and labels each segment with letters in monotonic order (a, b, c, ...).
 
    Parameters:
    -----------
    df : pandas.DataFrame
        The input dataset.
    column : str
        The name of the column to segment.
    segments : list
        A list of numerical values defining the segment edges (including the leftmost and rightmost edges).
        For example, [0, 1, 2] defines segments: 0 <= x < 1, 1 <= x < 2.

    """
    # Remove duplicates and sort the segments
    segments = sorted(set(segments))
 
    # Check if the number of bins exceeds the number of available letters
    num_bins = len(segments) - 1
    letters = list(string.ascii_lowercase)
    if num_bins > len(letters):
        # Extend letters list to accommodate more bins
        letters = [f"{letters[i % 26]}{(i // 26) + 1}" for i in range(num_bins)]
    else:
        letters = letters[:num_bins]
 
    # Create labels for the segments with letters
    labels = [f"{letters[i]}. [{segments[i]} - {segments[i+1]}>" for i in range(num_bins)]
    return pd.cut(df[column], bins=segments, labels=labels, include_lowest=True, right=False)

# COMMAND ----------

X_train['Rango_PD12_GRANULAR_AJUSTE'] = assign_segments(X_train, 'PD12_GRANULAR_AJUSTE', [0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.2, 1])

X_train.groupby('Rango_PD12_GRANULAR_AJUSTE').agg({'DEF_60_BLOQ_REF_12' : ['mean'],
                                                   'PD12_GRANULAR_AJUSTE' : ['count', 'mean'],
                                                   'y_quantile_25' : ['mean'],
                                                   'y_quantile_50' : ['mean'],
                                                   'y_quantile_75' : ['mean']}).reset_index()


# COMMAND ----------

#X_train[X_train.CODMES_PROD.between(202205, 202207)].groupby('Rango_PD12_GRANULAR_AJUSTE').agg({'DEF_60_BLOQ_REF_12' : ['mean']}).reset_index()
#X_train[X_train.CODMES_PROD.between(202211, 202301)].groupby('Rango_PD12_GRANULAR_AJUSTE').agg({'DEF_60_BLOQ_REF_12' : ['mean']}).reset_index()
X_train[X_train.CODMES_PROD.between(202302, 202305)].groupby('Rango_PD12_GRANULAR_AJUSTE').agg({'DEF_60_BLOQ_REF_12' : ['mean']}).reset_index()


# COMMAND ----------

X_train.groupby(['Rango_PD12_GRANULAR_AJUSTE', 'CODMES_PROD']).agg({'DEF_60_BLOQ_REF_12' : ['mean']}).reset_index().pivot_table(index='Rango_PD12_GRANULAR_AJUSTE', columns='CODMES_PROD', values='DEF_60_BLOQ_REF_12')



# COMMAND ----------

plot_calibration(X_train['y_quantile_50'], X_train['DEF_60_BLOQ_REF_12'], 
                 bins=20, label='y_quantile_50', 
                 secondary_series=[X_train.y_quantile_25, X_train.y_quantile_75], 
                 secondary_labels=['y_quantile_25', 'y_quantile_75'])


# COMMAND ----------

plot_calibration(X_train['y_quantile_50'], X_train['DEF_60_BLOQ_REF_12'], 
                 bins=10, label='y_quantile_25')

