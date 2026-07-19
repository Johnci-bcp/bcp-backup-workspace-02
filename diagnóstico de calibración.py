# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/jcaballerot@bcp.com.pe/bcp-coemmgr-monitoring/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

import shap
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import pyarrow

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.ensayo_wkc')
pddf = df.toPandas()
pddf = pddf[(pddf.CODMES.between(202305, 202308)) & (pddf.pd12_macro_ajustado < 0.14)]



# COMMAND ----------

import pandas as pd
import numpy as np

def generate_bootstrap(df, n_samples=1000, sample_percentage=0.1, 
                       probability_col='probability', event_col='default'):
    """
    Generates bootstrap samples and calculates the difference between the estimated probability and event ratio.
 
    Parameters:
    df (pd.DataFrame): Original DataFrame.
    n_samples (int): Number of bootstrap samples to generate.
    sample_percentage (float): Sampling percentage for each sample.
    probability_col (str): Name of the column for estimated probability.
    event_col (str): Name of the column for event ratio.
 
    Returns:
    differences_df (pd.DataFrame): DataFrame with sample number and differences sorted from highest to lowest.
    sample_indices (list): List of arrays containing the indices of instances in each sample.
    """
    sample_size = int(len(df) * sample_percentage)
    differences = []
    sample_indices = []
 
    for i in range(n_samples):
        # Resampling with replacement
        sample = df.sample(n=sample_size, replace=True)
        indices_sample = sample.index.values  # Indices of instances in the sample
        sample_indices.append(indices_sample)
 
        # Calculate means of estimated probability and event ratio
        prob_mean = sample[probability_col].mean()
        event_ratio_mean = sample[event_col].mean()
 
        # Calculate difference
        difference =  event_ratio_mean - prob_mean
 
        differences.append({'sample_number': i+1, 
                            'N': sample_size,
                            'difference': difference, 
                            'event_ratio': event_ratio_mean,
                            'probability': prob_mean})
 
    # Create DataFrame of differences and sort
    differences_df = pd.DataFrame(differences)
    differences_df = differences_df.sort_values(by='difference', ascending=False).reset_index(drop=True)
 
    return differences_df, sample_indices

# COMMAND ----------

differences_df, sample_indices = generate_bootstrap(pddf,
                                                     n_samples = 1, 
                                                    sample_percentage = 1, 
                                                    probability_col = 'pd12_macro_ajustado', 
                                                    event_col = 'DEF12')
differences_df

# COMMAND ----------

# MAGIC %%time
# MAGIC differences_df, sample_indices = generate_bootstrap(pddf,
# MAGIC                                                      n_samples = 1_0, 
# MAGIC                                                     sample_percentage = 0.1, 
# MAGIC                                                     probability_col = 'pd12_macro_ajustado', 
# MAGIC                                                     event_col = 'DEF12')
# MAGIC differences_df.head()

# COMMAND ----------

sample_number = 1
pddf['target'] = pd.Series(pddf.index).apply(lambda x: 1 if x in sample_indices[sample_number - 1] else 0)

# COMMAND ----------

pddf[pddf.CODMES.between(202305, 202308)].target.describe()

# COMMAND ----------

pddf.columns

# COMMAND ----------

features = list(set(pddf.columns) - set(['pd12_macro_ajustado', 'DEF6', 'DEF12', 'CODCLAVECTA', 'CODCLAVECIC', 'CODCLAVEOPECTA', 'CODCLAVECTA', 'CODMES', 'CODCLAVEUNICOCLI', 'target']))

pddf[features] = pddf[features].astype(float)

# COMMAND ----------

train, test = train_test_split(pddf[pddf.CODMES.between(202305, 202308)],
                               test_size = 0.2,
                               stratify = pddf[pddf.CODMES.between(202305, 202308)].target,
                               random_state = 123)


# COMMAND ----------

xgboost = xgb.XGBClassifier(learning_rate = 0.01,
                            loss = 'binary:logistic',
                            n_estimators = 100,
                            early_stopping_rounds = 10,
                            eval_metric = 'auc',
                            max_depth = 6,
                            min_child_weight = 30,
                            subsample = 0.6)



# COMMAND ----------

xgboost.fit(train[features],
            train.target,
            eval_set = [(train[features], train.target), (test[features], test.target)],
            verbose = True)

# COMMAND ----------


explainer = shap.TreeExplainer(xgboost)
shap_values = explainer.shap_values(test[features])


# COMMAND ----------

shap.initjs()
shap.summary_plot(shap_values, test[features]) 

# COMMAND ----------

shap.dependence_plot("MTO_ABODEP_AVGU03", shap_values, test[features])
