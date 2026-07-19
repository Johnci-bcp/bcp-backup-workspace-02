# Databricks notebook source
# MAGIC %pip install --trusted-host 10.79.236.20 --index-url https://10.79.236.20/artifactory/api/pypi/python-pypi/simple xgboost

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import pyspark.sql.functions as f
import xgboost as xgb
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
import seaborn as sns

# COMMAND ----------

with open('/Workspace/Repos/alvaroevangelio@bcp.com.pe/py-pyneg-estimador-ingresos-pyme/exploratory/notebooks/config.py', 'r') as archivo:
  codigo = archivo.read()
exec(codigo)

# COMMAND ----------

universo = spark.read.format("parquet").load(f"{storage_temp_ddv_path}/est_fad_mvp2_universo_pilotos_202402_killers") 
universo = universo.filter(f.col('flg_pasakillers')==1)
base_desarrollo =  spark.read.format("parquet").load(f"{storage_temp_ddv_path}/development_base_tuned_est_fad_mvp_2_vf_vf") 
relaciones = spark.read.format("parquet").load(f"{storage_temp_ddv_path}/relaciones_codinterno")

# COMMAND ----------

variables_mas_importantes_modelo_mvp2 = ['MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12_AGGSUM', 
                   'MTOSALDOPROMEDIOVIGSOL_1000_countPrev12_ANT_PER_Deu90k_med',
                   'can_mto_tmo_tot_sol_prm_u9m']

# COMMAND ----------

variables_todo = ['MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12_AGGSUM',
'MTOSALDOPROMEDIOVIGSOL_1000_countPrev12_ANT_PER_Deu90k_med',
'can_mto_tmo_tot_sol_prm_u9m',
'MTOCUOTAPRESUNTA_meanPrev12_SEG_ratio',
'can_tkt_tmo_tot_prm_u9m',
'rcc_mto_sld_py2_med_u12',
'MTOTOTALABONOS_NUMABONOS_rat_avg12_avg12',
'isav_mto_opea_sav_ahs_prm_u12',
'MTOPRINCIPALSOL_rat_avg6_avg12_ZN_PASTRX_med',
'numempleados',
'dec_var_DEUDA_PYME_meanPrev12',
'MONTO_COSECHA_PYME_meanPrev12',
'isav_tkt_opec_pago_srv_prm_p6m',
'can_ctd_tmo_tot_trf_dig_prm_u3m',
'MTOCUOTAPRESUNTA_ANT_REN_ratio',
'can_mto_tmo_ven_sol_prm_u12',
'GEO_C3k_CUOTA_SUM',
'can_mto_tmo_bmo_prm_u3m',
'isav_tkt_opec_pago_srv_sol_prm_u6m',
'pos_mto_trx_g25_prm_u9m',
'RAT_PAS_ACT_meanPrev6_ANT_PER_med',
'can_tkt_tmo_tot_dig_prm_u12',
'pos_tkt_trx_td_prm_u9m',
'can_tkt_tmo_atm_ret_prm_u9m',
'isav_tkt_opec_trnf_prm_p6m',
'GEO_NCC_CUOTA_TCK_AE',
'GEO_NT_FPAS6_TCK']

# COMMAND ----------

variables_modelo_representatividad = [
'MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12_AGGSUM',
'MTOSALDOPROMEDIOVIGSOL_1000_countPrev12_ANT_PER_Deu90k_med',
'can_mto_tmo_tot_sol_prm_u9m',
'MTOCUOTAPRESUNTA_meanPrev12_SEG_ratio',
'rcc_mto_sld_py2_med_u12',
'isav_mto_opea_sav_ahs_prm_u12',
'MTOPRINCIPALSOL_rat_avg6_avg12_ZN_PASTRX_med'
]

# COMMAND ----------

# MAGIC %md
# MAGIC print(universo.count())
# MAGIC print(base_desarrollo.count())
# MAGIC print(relaciones.count())

# COMMAND ----------

# Le pegamos al universo cierta información de aquellos clientes que SI están en la base de desarrollo

universo2 = universo.join(relaciones, on=['codclavecic'], how='left')
universo2 = universo2.join(base_desarrollo.select(['codinternocomputacional', 'sample', 'codmes_flujo', 'prediction']), on=['codinternocomputacional'], how='left')
universo2 = universo2.withColumn('target', f.when(f.col('sample').isNotNull(), 1).otherwise(0))
universo2 = universo2.withColumn('sample', f.when(f.col('sample').isNotNull(), f.col('sample')).otherwise('pob_no_mod'))

# Nos quedamos con la info de los clientes que SOLO están en al base de sarrollo
base_desarrollo_unico = base_desarrollo.join(universo2, on=['codinternocomputacional'], how='left_anti').withColumn('target', f.lit(1))

# Montamos el dataset final
sdf = universo2.select(['codinternocomputacional', 'target', 'sample'] + variables_todo).union(base_desarrollo_unico.select(['codinternocomputacional', 'target', 'sample'] + variables_todo))

# COMMAND ----------

df = sdf.toPandas()

# COMMAND ----------

# Iterar sobre cada variable y su respectivo eje
for variable in variables_mas_importantes_modelo_mvp2:
    plt.figure(figsize=(8, 4))
    sns.boxplot(x='sample', y=variable, data=df[df['sample']!='pob_no_mod'][['sample'] + variables_mas_importantes_modelo_mvp2], showfliers=False)
    plt.title(f"Distribución de {variable})")
    plt.show()

# COMMAND ----------

oot = df.groupby('target', group_keys = False).apply(lambda x: x.sample(frac=0.1, random_state=10))

train = df.drop(oot.index)

# COMMAND ----------

train0 = train[train['target'] == 0]
train0_red = train0.sample(frac=0.2, random_state = 10)
train1 = train[train['target'] == 1]

len(oot)
len(train0)
len(train0_red)
len(train1)

train_mod = pd.concat([train0_red, train1], ignore_index=True)

# COMMAND ----------

ratio = float(np.sum(train_mod['target'] == 0)) / np.sum(train_mod['target'] == 1)
model = xgb.XGBClassifier(max_depth = 5,
                          n_estimators = 100,
                          scale_pos_weight = ratio,
                          objective = 'binary:logistic',
                          eval_metric = 'auc',
                          use_label_encoder = False,
                          seed = 123,
                          subsample = 0.7,
                          colsample_bytree = 0.8,
                          learning_rate = 0.01,
                          min_child_weight = round(len(train_mod)*0.02))

# COMMAND ----------

# Entrenar el modelo en todo el conjunto de entrenamiento
model.fit(train_mod[variables_modelo_representatividad], train_mod['target'])
 
# Predecir probabilidades en el conjunto de validación OOT
oot['predict'] = model.predict_proba(oot[variables_modelo_representatividad])[:, 1]
 
# Calcular ROC AUC en el conjunto OOT
train_auc = roc_auc_score(train_mod['target'], model.predict_proba(train_mod[variables_modelo_representatividad])[:, 1])
oot_auc = roc_auc_score(oot['target'], oot['predict'])

print("ROC AUC on TRAIN dataset:", train_auc)
print("ROC AUC on OOT dataset:",   oot_auc)

# COMMAND ----------

oot[['target', 'sample', 'predict']]

# COMMAND ----------

for i in [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]:

    rep = oot[oot['predict']>=i]
    no_rep = oot[oot['predict']<i]

    rep_mod = rep[rep['target']==1].shape[0]
    rep_uni = rep[rep['target']==0].shape[0]

    no_rep_mod = no_rep[no_rep['target']==1].shape[0]
    no_rep_uni = no_rep[no_rep['target']==0].shape[0]

    total_mod = oot[oot['target']==1].shape[0]
    total_uni = oot[oot['target']==0].shape[0]

    porc_mod = rep_mod/total_mod
    porc_uni = rep_uni/total_uni

    print("Treshold:", i)
    print("% modelamiento: ", round(porc_mod,2),"   ", "% universo: ", round(porc_uni,2))

# COMMAND ----------

from xgboost import plot_importance
plot_importance(model, importance_type='gain')
plt.show()

# COMMAND ----------

importances = model.get_booster().get_score(importance_type='weight')
importances_df = pd.DataFrame(list(importances.items()), columns=['Variable', 'Importancia'])
importances_df.sort_values('Importancia', ascending = False)

importances_df.sort_values('Importancia', ascending = False).Importancia.min()/importances_df.sort_values('Importancia', ascending = False).Importancia.sum()

# COMMAND ----------

importances_df

# COMMAND ----------

# Ordenar el DataFrame 'oot' por la columna 'predict' en orden descendente
oot_sorted = oot.sort_values(by='predict', ascending=False)
 
# Calcular el porcentaje acumulativo de verdaderos positivos (target == 1)
oot_sorted['cumulative_true'] = np.cumsum(oot_sorted['target']) / sum(oot_sorted['target'])
 
# Calcular el porcentaje acumulativo de verdaderos negativos (target == 0)
oot_sorted['cumulative_false'] = np.cumsum(1 - oot_sorted['target']) / (len(oot_sorted['target']) - sum(oot_sorted['target']))
 
# Agregar la columna 'predict' como percentiles para el eje X
oot_sorted['percentile'] = np.arange(1, len(oot_sorted) + 1) / len(oot_sorted)

# COMMAND ----------

# Crear una figura y un eje
plt.figure(figsize=(10, 6))
ax = plt.gca()
 
# Graficar las líneas acumulativas de verdaderos positivos y negativos
ax.plot(oot_sorted['percentile'], oot_sorted['cumulative_true'], label='Cumulative True (1)', color='blue')
ax.plot(oot_sorted['percentile'], oot_sorted['cumulative_false'], label='Cumulative False (0)', color='red')
 
# Añadir etiquetas y título
plt.title('Cumulative Gain Chart with Predict Threshold for OOT DataFrame')
plt.xlabel('Predict Threshold Percentile')
plt.ylabel('Percentage / Predict Value')
plt.legend()
plt.grid(True)
 
# Mostrar el gráfico
plt.show()

# COMMAND ----------

# Asumiendo que 'oot' es tu DataFrame y ya está cargado
plt.figure(figsize=(8, 6))
sns.boxplot(x='target', y='predict', data=oot)
plt.title('Comparison of Predict Values for Target Groups')
plt.xlabel('Target')
plt.ylabel('Predict Probability')
plt.grid(True)
plt.show()

# COMMAND ----------

plt.figure(figsize=(10, 6))
sns.histplot(oot[oot['target']==1]['predict'], kde=True, color='blue')
plt.title('Histogram of Data Column')
plt.xlabel('Data Values')
plt.ylabel('Frequency')
plt.show()

# COMMAND ----------

oot.columns

# COMMAND ----------

# Función para crear la columna de grupo basado en intervalos de 'predict'
def assign_groups(row, intervals):
    if row['target'] == 1:
        return "Target 1"
    else:
        for i, (low, high) in enumerate(intervals):
            if low <= row['predict'] < high:
                return f"[{low}, {high})"
    return None
 
n_grupos = 10
# Definir los intervalos de 0.05 en 0.05 para la población 'target = 0'
intervals = [(i/n_grupos, (i+1)/n_grupos) for i in range(n_grupos)]
intervals = [(0, 0.3), (0.3, 0.35), (0.35,0.4), (0.4,0.5), (0.5,0.6), (0.6,1)]
 
# Añadir columna de grupo
oot['group'] = oot.apply(lambda row: assign_groups(row, intervals), axis=1)
 
# Ver las primeras filas del dataframe
oot[['predict', 'target', 'group']].head()

# COMMAND ----------

pd.pivot_table(data=oot, index='group', columns='target', values='codinternocomputacional', aggfunc='count')

# COMMAND ----------

for variable in variables_mas_importantes_modelo_mvp2:
    plt.figure(figsize=(18, 4))
    sns.boxplot(x='group', y=variable, data=oot, showfliers=False)
    plt.title(f"Distribución de {variable})")
    plt.show()
