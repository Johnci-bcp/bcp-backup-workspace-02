# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/jcaballerot@bcp.com.pe/bcp-coemmgr-monitoring/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

# MAGIC %%capture
# MAGIC !pip3 install shap
# MAGIC !pip3 install xgboost

# COMMAND ----------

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

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
 
def entropy(y_true):
    """
    Calculate the entropy of the target variable.
    
    Parameters:
    - y_true (array-like): Array of true target values.
    
    Returns:
    - entropy (float): Entropy of the target values.
    """
    y_true = np.array(y_true, dtype=int)  # Ensure data is of integer type
    p = np.bincount(y_true) / len(y_true)
    p = p[p > 0]  # Remove zero probabilities
    return -np.sum(p * np.log2(p))

    
def calculate_classification_loss_and_plot(df, variable, target, num_bins=10, loss_function='entropy'):
    """
    Calculate the classification loss function (entropy or error) for different cut points of a given variable and generate plots for these calculations.
    
    Parameters:
    - df (DataFrame): Pandas DataFrame containing the dataset.
    - variable (str): The name of the variable to evaluate.
    - target (str): The name of the target variable.
    - num_bins (int, optional): Number of bins to divide the variable into. Default is 10.
    - loss_function (str, optional): Loss function to use ('entropy' or 'error'). Default is 'entropy'.
    
    Returns:
    - min_loss (float): The minimum loss value across all cut points.
    - suggested_cut (float): The optimal cut point that yields the minimum loss.
    - cut_points (array): Array of cut points used.
    - losses (list): List of loss values corresponding to each cut point.
    - left_counts (list): List of counts of samples to the left of each cut point.
    - right_counts (list): List of counts of samples to the right of each cut point.
    """
    # Handle missing values
    df_clean = df.dropna(subset=[variable])
    cut_points = np.percentile(df_clean[variable], np.linspace(0, 100, num_bins + 1))[1:-1]  # Exclude min and max
 
    losses = []
    left_counts = []
    right_counts = []
 
    y_true = df_clean[target].values
 
    for threshold in cut_points:
        mask = df_clean[variable] <= threshold
        left_count = np.sum(mask)
        right_count = len(y_true) - left_count
 
        if left_count > 0:
            left_loss = entropy(y_true[mask]) if loss_function == 'entropy' else np.mean(y_true[mask] != np.argmax(np.bincount(y_true[mask])))
        else:
            left_loss = 0
 
        if right_count > 0:
            right_loss = entropy(y_true[~mask]) if loss_function == 'entropy' else np.mean(y_true[~mask] != np.argmax(np.bincount(y_true[~mask])))
        else:
            right_loss = 0
 
        proportion_left = left_count / len(y_true)
        proportion_right = right_count / len(y_true)
 
        weighted_loss = (proportion_left * left_loss) + (proportion_right * right_loss)
        losses.append(weighted_loss)
        left_counts.append(left_count)
        right_counts.append(right_count)
 
    min_loss_index = np.argmin(losses)
    suggested_cut = cut_points[min_loss_index]
 
    return min(losses), suggested_cut, cut_points, losses, left_counts, right_counts
 
def plot_best_classification_variable(df, variables, target, num_bins=10, loss_function='entropy'):
    """
    Evaluate multiple variables to determine which provides the best split based on the classification loss function.
    Plots the loss function for the variable with the best cut.
    
    Parameters:
    - df (DataFrame): Pandas DataFrame containing the dataset.
    - variables (list of str): List of variable names to evaluate.
    - target (str): The name of the target variable.
    - num_bins (int, optional): Number of bins to divide each variable into. Default is 10.
    - loss_function (str, optional): Loss function to use ('entropy' or 'error'). Default is 'entropy'.
    
    Returns:
    - results_df (DataFrame): DataFrame containing results for all variables evaluated.
    """
    results = []
 
    for var in variables:
        (min_loss, suggested_cut, cut_points, losses, left_counts, right_counts) = calculate_classification_loss_and_plot(
            df, var, target, num_bins, loss_function
        )
        results.append({
            'Variable': var,
            'Min Loss Function': min_loss,
            'Suggested Cut': suggested_cut,
            'Left Count': left_counts[np.argmin(losses)],
            'Right Count': right_counts[np.argmin(losses)]
        })
 
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by='Min Loss Function')  # Sort by Min Loss Function in ascending order
 
    # Identify the best variable
    best_variable = results_df.loc[results_df['Min Loss Function'].idxmin()]
 
    best_var = best_variable['Variable']
    _, suggested_cut, cut_points, losses, _, _ = calculate_classification_loss_and_plot(df, best_var, target, num_bins, loss_function)
 
    # Plot the loss function for the best variable
    plt.figure(figsize=(8, 4))
    plt.plot(cut_points, losses, marker='o', linestyle='-', color='b', label='Loss Function')
    plt.axvline(x=suggested_cut, color='r', linestyle='--', label='Suggested Cut')
    plt.xlabel(f'Percentiles of {best_var}', fontsize=10)
    plt.ylabel('Loss Function', fontsize=10)
    plt.title(f'Loss Function vs Percentiles of {best_var} for {target}', fontsize=12)
    plt.legend(fontsize=9)
    plt.grid(True)
    plt.tight_layout()
    plt.show()
 
    return results_df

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

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.BaseCen_09')
df = df.filter(F.col('PRODUCTO_PYME1') != 'ADQUISICIO')
df = df.filter(F.col('CODMES').between(202210, 202406))
#df = df.filter(F.col('CODMES').between(202306, 202311))
# df = df.filter(F.col('PD_FINAL') <= 0.14)


# COMMAND ----------


df = df.select(['CODMES', 'CODCLAVEUNICOCLIDL', 'CODINTERNOCOMPUTACIONAL', 'PD_FINAL', 'DEF12', 'MTO_VTAEST', 'MTO_VTAEST_PERFALPCEN', 'R_MTOAPROB_VTAEST', 'MTO_DEURCCVIG_AVGU06', 'MONTO'] + [x for x in df.columns if 'var_' in x] + [x for x in df.columns if 'FLG' in x.upper()])

df = df.withColumnRenamed('CODCLAVEUNICOCLIDL', 'CODCLAVEUNICOCLI')
df = df.withColumnRenamed('CODMES', 'CODMES_VENTA')

df = df.withColumn('RAT_DECRDEU_DEUDPROM_6M', F.col('var_modrcc02')/F.col('MTO_DEURCCVIG_AVGU06'))
df = df.withColumn('CODMES', add_codmes_spark('CODMES_VENTA', -2))


# COMMAND ----------

rcc = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_rcc_deudas_prod')
rcc2 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_rcc_evoluciondeudas_prod')
act  = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_activos_experiencia_prod')
pas = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_pasivos_saldos_prod')
pas2 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_pasivos_evolucionsaldos_prod')
trx = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_transacciones_evolucion_prod')


dfRes = df.join(rcc,  on = ['CODCLAVEUNICOCLI', 'CODMES'], how = 'left')
dfRes = dfRes.join(rcc2, on = ['CODCLAVEUNICOCLI', 'CODMES'], how = 'left')
dfRes = dfRes.join(act,  on = ['CODINTERNOCOMPUTACIONAL', 'CODMES'], how = 'left')
dfRes = dfRes.join(pas,  on = ['CODINTERNOCOMPUTACIONAL', 'CODMES'], how = 'left')
dfRes = dfRes.join(pas2, on = ['CODINTERNOCOMPUTACIONAL', 'CODMES'], how = 'left')
dfRes = dfRes.join(trx,  on = ['CODINTERNOCOMPUTACIONAL', 'CODMES'], how = 'left')

start = time.time()
write_to_storage_partitioned(dfRes,
                            'BaseCen_09_features_temp',
                            'CODMES',
                             npart=20,
                             dropOld = True)
elapsed = time.time() - start
print("Process elapsed : %f minutes" %(elapsed/60))

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.BaseCen_09_features_temp')
df = df.filter(F.col('CODMES').between(202210, 202311))
pddf = df.toPandas()

# COMMAND ----------

# MAGIC %%time
# MAGIC differences_df, sample_indices = generate_bootstrap(pddf,
# MAGIC                                                      n_samples = 1, 
# MAGIC                                                     sample_percentage = 1, 
# MAGIC                                                     probability_col = 'PD_FINAL', 
# MAGIC                                                     event_col = 'DEF12')
# MAGIC differences_df.head()

# COMMAND ----------

# MAGIC %%time
# MAGIC differences_df, sample_indices = generate_bootstrap(pddf[['PD_FINAL', 'DEF12']],
# MAGIC                                                      n_samples = 10_00_000, 
# MAGIC                                                     sample_percentage = 0.15, 
# MAGIC                                                     probability_col = 'PD_FINAL', 
# MAGIC                                                     event_col = 'DEF12')
# MAGIC differences_df.head()

# COMMAND ----------

#sample_number = 687792
#pddf['target'] = pd.Series(pddf.index).apply(lambda x: 1 if x in sample_indices[sample_number - 1] else 0)

# pddf['target'] = pddf.PD_FINAL.apply(lambda x: 1 if x > 0.04 and x <= 0.08 else 0)

pddf = pddf[pddf.PD_FINAL <= 0.105]
pddf['target'] = pddf.RAT_DECRDEU_DEUDPROM_6M.apply(lambda x: 1 if x < 0.038 else 0)*pddf.PD_FINAL.apply(lambda x: 1 if 0.04 < x < 0.08 else 0)



# COMMAND ----------

string_columns = list(pddf.select_dtypes(include=['object']).columns)
categorical_columns = list(pddf.select_dtypes(include=['category']).columns)

features = list(set(pddf.columns) - set(['CODMES', 'CODMES_VENTA', 'CODCLAVEUNICOCLI', 'CODINTERNOCOMPUTACIONAL', 'PD_FINAL', 'DEF12', 'target'] + string_columns + categorical_columns))

pddf[features] = pddf[features].astype(float)

# COMMAND ----------

import shap
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import pyarrow

# COMMAND ----------

train, test = train_test_split(pddf,
                               test_size = 0.3,
                               stratify = pddf.target,
                               random_state = 123)

import numpy as np
from collections import Counter

counter = Counter(train.target)
neg, pos = counter[0], counter[1]
scale_pos_weight = neg / pos


# COMMAND ----------

xgboost = xgb.XGBClassifier(learning_rate = 0.05,
                            objective = 'binary:logistic',
                            n_estimators = 500,
                            early_stopping_rounds = 20,
                            eval_metric = 'auc',
                            max_depth = 5,
                            min_child_weight = 50,
                            scale_pos_weight = scale_pos_weight,
                            grow_policy = 'lossguide',
                            subsample = 0.5)


# COMMAND ----------

xgboost.fit(train[features],
            train.target,
            eval_set = [(train[features], train.target), (test[features], test.target)],
            verbose = True)
            

# COMMAND ----------

pdImportances = pd.DataFrame({'features' : xgboost.feature_names_in_,
                              'importance' : xgboost.feature_importances_}).sort_values('importance', ascending = False)
pdImportances.head(100)

# COMMAND ----------


explainer = shap.TreeExplainer(xgboost)
shap_values = explainer.shap_values(train[xgboost.feature_names_in_])

shap.initjs()
shap.summary_plot(shap_values, train[xgboost.feature_names_in_]) 

# COMMAND ----------

shap.dependence_plot("MONTO", shap_values, train[xgboost.feature_names_in_])

# COMMAND ----------

shap.dependence_plot("MTOTOTALABONOS_1000_countPrev12", shap_values, train[xgboost.feature_names_in_])

# COMMAND ----------

shap.dependence_plot("var_MTOSALDOFINMESVIGSOL_meanPrev12", shap_values, train[xgboost.feature_names_in_])

# COMMAND ----------

plot_best_regression_variable(train, ['MONTO'], 'target', num_bins=20)

# COMMAND ----------

plot_best_classification_variable(train, ['var_MTOSALDOFINMESVIGSOL_meanPrev12'], 'target', num_bins=20)

# COMMAND ----------

import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, DecisionTreeRegressor

feats = pdImportances.features.tolist() + ['MONTO']

clf = DecisionTreeClassifier(max_depth = 5, min_samples_leaf = 0.1, class_weight = 'balanced')
clf.fit(train[feats].fillna(0), train.target)

#clf = DecisionTreeRegressor(max_depth=3, min_samples_leaf=0.2)
#clf.fit(train[feats].fillna(0), train.PD_FINAL)

plt.figure(figsize=(20,10))
plot_tree(clf, filled=True, feature_names=feats)
plt.show()

# COMMAND ----------

plot_best_classification_variable(train[train.RAT_DECRDEU_DEUDPROM_6M <= 0.038], ['DEUDA_VIGENTE_S_HIP_rat_avg6_avg12'], 'target', num_bins=20)

# COMMAND ----------

plot_best_classification_variable(train[train.RAT_DECRDEU_DEUDPROM_6M <= 0.038], ['DEUDA_VIGENTE_S_HIP_rat_avg6_avg12'], 'DEF12', num_bins=20)

# COMMAND ----------

clf.predict_proba(pddf[feats].fillna(0))[:, 1]

# COMMAND ----------

# pddf = pddf[pddf.CODMES_VENTA.between(202309, 202311)]

pddf['FLG_PERFIL_COMBINADO'] = clf.predict_proba(pddf[feats].fillna(0))[:, 1]

pddf['FLG_PERFIL_ML1'] = pddf.RAT_DECRDEU_DEUDPROM_6M.apply(lambda x: 1 if x > 0.038 else 0)
pddf['FLG_PD_BAJA'] = pddf.PD_FINAL.apply(lambda x: 1 if 0.04 < x < 0.08 else 0)

pddf.groupby(['target']).aggregate({'CODINTERNOCOMPUTACIONAL' : 'count', 
                                                                    'PD_FINAL' : 'mean',
                                                                    'DEF12' : 'mean'})


# COMMAND ----------

pddf.groupby(['FLG_PERFIL_COMBINADO']).aggregate({'CODINTERNOCOMPUTACIONAL' : 'count', 
                                                                    'PD_FINAL' : 'mean',
                                                                    'DEF12' : 'mean'})


# COMMAND ----------

[x for x in pdImportances.features.tolist() if 'DEUDA_VIGENTE' in x]

# COMMAND ----------

pddf.groupby(['FLG_MONTOBAJO', 'FLG_PERFIL_JC3']).aggregate({'CODINTERNOCOMPUTACIONAL' : 'count', 
                                                              'target' : 'mean'})
