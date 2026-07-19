# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/jcaballerot@bcp.com.pe/bcp-coemmgr-monitoring/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

from sklearn.metrics import roc_curve, auc
 
def plot_roc_curve_and_gini(probabilities, target):
    # Compute ROC curve and AUC
    fpr, tpr, thresholds = roc_curve(target, probabilities)
    roc_auc = auc(fpr, tpr)
    # Compute Gini coefficient
    gini = 2 * roc_auc - 1
    # Plot ROC curve
    plt.figure(figsize=(10, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    # Labels and title
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve and Gini (Gini = {gini:.2f})')
    plt.legend(loc='lower right')
    # Show plot
    plt.grid(True)
    plt.show()


# COMMAND ----------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

def plot_ks_distribution(probabilities, target, x_lim = 1):
    # Convert to DataFrame
    data = pd.DataFrame({'probabilities': probabilities, 'target': target})
    # Split the data based on the target (0 or 1)
    data_0 = data[data['target'] == 0]
    data_1 = data[data['target'] == 1]
    # Create figure and two axes
    fig, ax1 = plt.subplots(figsize=(10, 6))
    # Plot histogram for target 0 and target 1 on ax1 (density plot)
    ax1.hist(data_0['probabilities'], bins=50, alpha=0.5, color='green', label='Target 0', density=True)
    ax1.hist(data_1['probabilities'], bins=50, alpha=0.5, color='red', label='Target 1', density=True)
    ax1.set_xlabel('Predicted Probability')
    ax1.set_ylabel('Density')
    ax1.legend(loc='upper left')
    # Create a second y-axis for the CDF
    ax2 = ax1.twinx()
    # CDF for each group
    cdf_0 = np.sort(data_0['probabilities'])
    cdf_1 = np.sort(data_1['probabilities'])
    # Create evenly spaced probability points for comparison
    common_probabilities = np.linspace(0, 1, 1000)
    y_0 = np.searchsorted(cdf_0, common_probabilities, side='right') / len(cdf_0)
    y_1 = np.searchsorted(cdf_1, common_probabilities, side='right') / len(cdf_1)
    # Compute KS statistic
    ks_statistic, p_value = stats.ks_2samp(data_1['probabilities'], data_0['probabilities'])
    # KS line
    ks_idx = np.argmax(np.abs(y_0 - y_1))
    ks_value = np.abs(y_0[ks_idx] - y_1[ks_idx])
    ks_x = common_probabilities[ks_idx]
 
    # Plot CDFs on ax2
    ax2.plot(common_probabilities, y_0, color='green', label='CDF Target 0')
    ax2.plot(common_probabilities, y_1, color='red', label='CDF Target 1')
    ax2.set_ylabel('CDF')
    ax1.set_xlim(0, x_lim)
    # KS line on the CDF plot
    ax2.vlines(ks_x, y_0[ks_idx], y_1[ks_idx], color='blue', linestyles='dashed', label=f'KS = {ks_value:.2f}')
    # Combine legends from both axes
    ax2.legend(loc='upper right')
    # Title and grid
    plt.title('Distributions and KS Statistic')
    plt.grid(True)
    # Show the plot
    plt.show()


# COMMAND ----------

from sklearn.metrics import confusion_matrix
import seaborn as sns
 
def plot_confusion_matrix(probabilities, target, threshold=0.5):
    # Convert probabilities into binary predictions based on the threshold
    predictions = (probabilities >= threshold).astype(int)
    # Compute confusion matrix
    cm = confusion_matrix(target, predictions)
    # Create a heatmap for the confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Predicted 0", "Predicted 1"],
                yticklabels=["Actual 0", "Actual 1"])
    # Labels and title
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(f'Confusion Matrix (Threshold = {threshold})')
    # Show plot
    plt.show()

# COMMAND ----------

from sklearn.metrics import precision_score, recall_score, f1_score
 
def plot_metrics_vs_thresholds(probabilities, target, x_lim = 1):
    # Define thresholds to evaluate
    thresholds = np.linspace(0, 1, 100)
    # Arrays to store the metrics for each threshold
    precisions = []
    recalls = []
    f1_scores = []
    # Loop through thresholds and compute metrics
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        precisions.append(precision_score(target, predictions))
        recalls.append(recall_score(target, predictions))
        f1_scores.append(f1_score(target, predictions))
    # Plot the metrics against thresholds
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, precisions, label='Precision', color='blue')
    plt.plot(thresholds, recalls, label='Recall', color='green')
    #plt.plot(thresholds, f1_scores, label='F1 Score', color='red')
    plt.xlim(0, x_lim)

    # Labels and title
    plt.xlabel('Threshold')
    plt.ylabel('Metric Value')
    plt.title('Precision, Recall, and F1 Score vs. Threshold')
    plt.legend(loc='best')
    plt.grid(True)
    # Show the plot
    plt.show()
 


# COMMAND ----------

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
 
def calculate_metrics(probabilities, target, cutoff):
    # Convert probabilities into binary predictions based on the cutoff
    predictions = (probabilities >= cutoff).astype(int)
    # Calculate accuracy, precision, recall, and F1-score
    accuracy = accuracy_score(target, predictions)
    precision = precision_score(target, predictions)
    recall = recall_score(target, predictions)
    f1 = f1_score(target, predictions)
    # Return the calculated metrics
    return {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1
    }

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_harvest_alpha_top_comb_punctuated_drivers_leveled_recalculated')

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

alpha = alpha.filter(F.col('CODMES_PROD').between(202205, 202304))
pd_alpha = alpha.toPandas()

# COMMAND ----------

pd_alpha.loc[pd_alpha['DEF_60_BLOQ_REF_12'] == 1, 'PD12_GRANULAR_AJUSTE'] *= 1.2
pd_alpha.loc[pd_alpha['DEF_60_BLOQ_REF_12'] == 1, 'PD12_GRANULAR_AJUSTE'] += 0.02

pd_alpha['PD12_GRANULAR_AJUSTE'] = pd_alpha.PD12_GRANULAR_AJUSTE.clip(0, 1)

# COMMAND ----------


plot_ks_distribution(pd_alpha.PD12_GRANULAR_AJUSTE, pd_alpha.DEF_60_BLOQ_REF_12)


# COMMAND ----------

 plot_roc_curve_and_gini(pd_alpha.PD12_GRANULAR_AJUSTE, pd_alpha.DEF_60_BLOQ_REF_12)

# COMMAND ----------

plot_confusion_matrix(pd_alpha.PD12_GRANULAR_AJUSTE, pd_alpha.DEF_60_BLOQ_REF_12, threshold=0.08)

# COMMAND ----------

plot_metrics_vs_thresholds(pd_alpha.PD12_GRANULAR_AJUSTE, pd_alpha.DEF_60_BLOQ_REF_12)

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.CEF_ADM_LD_1')
pddf = df.toPandas().dropna()

# COMMAND ----------

plot_roc_curve_and_gini(pddf.PD_VENTA, pddf.DEF12)

# COMMAND ----------

plot_ks_distribution(pddf.PD_VENTA, pddf.DEF12, 0.6)


# COMMAND ----------

plot_roc_curve_and_gini(pddf[pddf.PD_VENTA < 0.1016].PD_VENTA, pddf[pddf.PD_VENTA < 0.1016].DEF12)

# COMMAND ----------

plot_ks_distribution(pddf[pddf.PD_VENTA < 0.1016].PD_VENTA, pddf[pddf.PD_VENTA < 0.1016].DEF12, 0.6)

# COMMAND ----------

plot_confusion_matrix(pddf.PD_VENTA, pddf.DEF12, threshold=0.1)

# COMMAND ----------

plot_metrics_vs_thresholds(pddf.PD_VENTA, pddf.DEF12, 0.75)

# COMMAND ----------


 calculate_metrics(pddf.PD_VENTA, pddf.DEF12, 0.1016)
