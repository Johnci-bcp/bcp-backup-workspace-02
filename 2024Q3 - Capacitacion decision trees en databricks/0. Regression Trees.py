# Databricks notebook source
# MAGIC %run "/Workspace/Users/jcaballerot@bcp.com.pe/2024Q3 - Capacitacion decision trees en databricks/libs/aux_funs"
# MAGIC

# COMMAND ----------

import matplotlib.pyplot as plt
import seaborn as sns

# COMMAND ----------



# COMMAND ----------

# MAGIC %md
# MAGIC ### 1. Preprocesamiento de Datos

# COMMAND ----------

pddf = pd.read_csv('/Workspace/Users/jcaballerot@bcp.com.pe/2024Q3 - Capacitacion decision trees en databricks/data/HM_FLUJOS_fad_mvp2.csv', index_col = 0)
pddf.head()

# COMMAND ----------

pddf.shape

# COMMAND ----------

pddf.describe()

# COMMAND ----------

pddf.groupby('codmes_flujo').size()

# COMMAND ----------

mean_values  = pddf.groupby('codmes_flujo').fad.mean()
count_values = pddf.groupby('codmes_flujo').fad.count()

# COMMAND ----------


# Crear una figura y un eje
fig, ax1 = plt.subplots(figsize=(8, 4))

ax1.bar(count_values.index, count_values, color='lightgrey', alpha=0.5, label='Materialidad')
ax2 = ax1.twinx()

# Graficar la línea del promedio
sns.lineplot(x=mean_values.index, y=mean_values, ax=ax2, color='blue', label='Average Value', marker='o')

# Etiquetas y título
ax1.set_xlabel('Codmes_flujo', fontsize = 10)
ax1.set_ylabel('N', color='grey')
ax2.set_ylabel('Average Value', color='blue')
plt.title('FAD por Codmes flujo')

# Ajustar la escala y los límites si es necesario
ax1.set_ylim(0, 1800)
ax2.set_ylim(0, 18000)

ax1.tick_params(axis='y', labelsize=8)
ax2.tick_params(axis='y', labelsize=8)

ax1.set_xticks(mean_values.index)
ax1.set_xticklabels(mean_values.index, fontsize=8)

# Mostrar leyendas
ax1.legend(loc='upper left')
ax2.legend(loc='upper right')

# Mostrar el gráfico
plt.show()
     

# COMMAND ----------

pddf.columns.tolist().remove('codme_venta', 'codmes_flujo')

# COMMAND ----------

features = ['rat_pas_act_meanprev6_ant_per_med',
 'mtoprincipalsol_rat_avg6_avg12_zn_pastrx_med',
 'mtosaldopromediovigsol_1000_countprev12_ant_per_deu90k_med',
 'mtocuotapresunta_meanprev12_seg_ratio',
 'mtocuotapresunta_ant_ren_ratio',
 'geo_ncc_cuota_tck_ae',
 'geo_c3k_cuota_sum',
 'geo_nt_fpas6_tck',
 'isav_tkt_opec_pago_srv_prm_p6m',
 'isav_tkt_opec_trnf_prm_p6m',
 'isav_tkt_opec_pago_srv_sol_prm_u6m',
 'isav_mto_opea_sav_ahs_prm_u12',
 'can_mto_tmo_tot_sol_prm_u9m',
 'can_tkt_tmo_tot_prm_u9m',
 'can_tkt_tmo_tot_dig_prm_u12',
 'can_mto_tmo_ven_sol_prm_u12',
 'can_mto_tmo_bmo_prm_u3m',
 'can_tkt_tmo_atm_ret_prm_u9m',
 'pos_tkt_trx_td_prm_u9m',
 'pos_mto_trx_g25_prm_u9m',
 'can_ctd_tmo_tot_trf_dig_prm_u3m',
 'rcc_mto_sld_py2_med_u12',
 'monto_cosecha_pyme_meanprev12',
 'dec_var_deuda_pyme_meanprev12',
 'mtototalcargos_numcargos_rat_avg12_avg12_aggsum',
 'mtototalabonos_numabonos_rat_avg12_avg12',
 'numempleados',
 'DEUDA_VIGENTE_S_HIP_meanPrev12',
 'MTOSALDOPROMEDIOVIGSOL_meanPrev12']

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2. Sampling
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC > OOS: Out of sample /
# MAGIC > OOT: Out of time

# COMMAND ----------

X = pddf
y = pddf.fad

# COMMAND ----------

from sklearn.model_selection import train_test_split  

X_train, X_test, y_train, y_test = train_test_split(X, y, 
                                                    stratify = X.codmes_flujo,
                                                    train_size = 0.6,
                                                    random_state = 123)


# COMMAND ----------

print(X_train.shape)
print(X_test.shape)

# COMMAND ----------


# Crear figura y subplot
fig, ax = plt.subplots(figsize=(8, 3))
sns.boxplot(data = y_train.values, orient="h", ax=ax)
ax.set_title('FAD')

# COMMAND ----------

y_train.describe()

# COMMAND ----------



import pandas as pd

def treat_outlier_IQR(series):
    # Calculate the Interquartile Range (IQR)
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1

    # Define the limits for outliers
    lower_limit = Q1 - 3 * IQR
    upper_limit = Q3 + 3 * IQR

    # Cap the extreme values to the defined limits
    treated_series = series.clip(lower_limit, upper_limit)
    print(f'Valid range: de {lower_limit} a {upper_limit}')
    return treated_series

# COMMAND ----------

y_train_t = treat_outlier_IQR(y_train)


# COMMAND ----------

y_train_t = y_train.clip(100, 30736.5)
y_test_t  = y_test.clip(100,  30736.5)

# COMMAND ----------


# Crear figura y subplots
fig, axes = plt.subplots(2, 1, figsize=(6, 4))

ax1 = axes[0]
sns.boxplot(data=y_test.values, orient="h", ax=ax1)
ax1.set_title('Variable Original', fontsize=10)

ax2 = axes[1]
sns.boxplot(data=y_test_t.values, orient="h", ax=ax2)
ax2.set_title('Variable Tratada', fontsize=10)
# Ajustar espaciado entre subplots
plt.tight_layout()

# Mostrar los gráficos
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3. Model Training, interpretation and Visualization
# MAGIC

# COMMAND ----------

from sklearn.tree import DecisionTreeRegressor
from sklearn import tree

# Definiendo modelo
dtree = DecisionTreeRegressor(max_depth = 3,
                              min_samples_leaf = 0.05,
                              random_state = 123)

model_tree = dtree.fit(X_train[features].fillna(X_train[features].median()), y_train_t)

# COMMAND ----------

len(features)

# COMMAND ----------

from sklearn import tree
import matplotlib.pyplot as plt

# Ajustar el tamaño de la figura
plt.figure(figsize=(60, 20))

# Graficar el árbol de decisión
tree.plot_tree(dtree,
               feature_names=features,
               filled=True,
               fontsize=20,  # Ajustar el tamaño de la fuente aquí
               node_ids=True)  # Opcional: añadir IDs a los nodos para referencia

# Mostrar el gráfico
plt.show()


# COMMAND ----------

# MAGIC %md
# MAGIC ### 4. Model Evaluation
# MAGIC

# COMMAND ----------



# COMMAND ----------


dtree.predict(X_train[features].fillna(0)[:1])


# COMMAND ----------


y_train_predictions = dtree.predict(X_train[features].fillna(X_train[features].mean()))
y_test_predictions  = dtree.predict(X_test[features].fillna(X_train[features].mean()))

X_train['prediction'] = y_train_predictions
X_test['prediction']  = y_test_predictions


# COMMAND ----------

X_test.head()

# COMMAND ----------

# MAGIC %md
# MAGIC ### R2

# COMMAND ----------

from sklearn.metrics import r2_score

# COMMAND ----------

r2_score(y_train_t, y_train_predictions)

# COMMAND ----------

r2_score(y_test_t, y_test_predictions)

# COMMAND ----------

y_train_t.groupby(X_train.codmes_flujo).apply(lambda group: r2_score(group, X_train.prediction.loc[group.index]))

# COMMAND ----------

y_test_t.groupby(X_test.codmes_flujo).apply(lambda group: r2_score(group, X_test.prediction.loc[group.index]))


# COMMAND ----------

# MAGIC %md
# MAGIC ### Precision

# COMMAND ----------

# Calcular la desviación porcentual
deviation = (X_test.prediction - y_test_t) / y_test_t * 100

# Definir los rangos
conditions = [
    (deviation >= -25) & (deviation <= 25),
    (deviation > 25),
    (deviation < -25)
]
choices = ['b. ±25%', 'a. > 25%', 'c. < -25%']

# Categorizar cada caso
deviation_category = np.select(conditions, choices)

# COMMAND ----------


category_counts_global = pd.Series(deviation_category).value_counts()
category_percentages = (category_counts_global / category_counts_global.sum()) * 100

category_counts_global_df = pd.DataFrame({
    'Count': category_counts_global,
    'Percentage': category_percentages})

category_counts_global_df

# COMMAND ----------


# Crear un DataFrame con los resultados
df = pd.DataFrame({
    'segment': X_test.codmes_flujo,
    'category': deviation_category})

# Contar los casos por categoría y segmentación
category_counts = df.groupby(['segment', 'category']).size().unstack(fill_value=0)
category_counts_normalized = category_counts.div(category_counts.sum(axis=1), axis=0)

# COMMAND ----------


# Graficar las barras apiladas
category_counts_normalized.plot(kind='bar', stacked=True, figsize=(8, 4), color=['#204e74', '#7ba2cd', '#dfe7f3'], width=1.0)

# Etiquetas y título
plt.title('Precision mensual')
plt.xlabel('Codmes_flujo', fontsize = 10)
plt.ylabel('Proporcion', fontsize = 10)
plt.legend(title='Rango', bbox_to_anchor=(1.05, 1), loc='upper left')

plt.xticks(rotation=0, fontsize=8)
plt.yticks(fontsize=8)

# Ajustar el gráfico
plt.tight_layout()

# Mostrar el gráfico
plt.show()
     

# COMMAND ----------

# MAGIC %md
# MAGIC ### Importancia

# COMMAND ----------

features

# COMMAND ----------

 
dtree.feature_importances_


# COMMAND ----------

importances = pd.DataFrame({'features' : features,
                            'importance' : dtree.feature_importances_}).sort_values('importance', ascending = False)
importances.loc[importances.importance > 0]


# COMMAND ----------

import matplotlib.pyplot as plt
import seaborn as sns

# Filtrar características con importancia mayor que 0
importances_filtered = importances.loc[importances.importance > 0]

# Configuración del estilo del gráfico
sns.set(style="whitegrid")

# Crear la paleta de colores en tonos de azul
custom_palette = sns.light_palette("#1C75BC", n_colors=len(importances_filtered), reverse=True)

# Crear el gráfico de barras
plt.figure(figsize=(8, 3))
sns.barplot(x='importance', y='features', data=importances_filtered, palette=custom_palette)

# Etiquetas y título
plt.title('Decision Tree - Feature Importances', fontsize=10)
plt.xlabel('Importance', fontsize=8)
plt.ylabel('Features', fontsize=8)

# Cambiar el tamaño de las etiquetas de los ticks de los ejes
plt.xticks(fontsize=8)
plt.yticks(fontsize=8)

# Quitar el borde superior y derecho
sns.despine()

# Mostrar el gráfico
plt.tight_layout()
plt.show()
     

# COMMAND ----------

# MAGIC %md
# MAGIC ### Estabilidad
# MAGIC

# COMMAND ----------

dtree.apply(pddf[features].fillna(pddf[features].mean()))

# COMMAND ----------


import pandas as pd
import numpy as np
from sklearn import tree
import matplotlib.pyplot as plt

# Aplicar el árbol a las observaciones para obtener los nodos a los que pertenece cada una
nodos = dtree.apply(pddf[features].fillna(pddf[features].mean()))
pred = dtree.predict(pddf[features].fillna(pddf[features].mean()))

# Crear un DataFrame para almacenar la información
df_nodos = pd.DataFrame({'Nodo': nodos,
                         'Predictions': np.round(pred, 0),
                         'Mes': pddf.codmes_flujo})

# Contar cuántas observaciones caen en cada nodo para cada mes
stability = df_nodos.groupby(['Mes', 'Predictions']).size().unstack(fill_value=0)

# COMMAND ----------

stability

# COMMAND ----------


import matplotlib.pyplot as plt

# Calcular las frecuencias relativas por mes
stability_relative = stability.div(stability.sum(axis=1), axis=0)

# Crear el gráfico de barras apiladas con frecuencias relativas y barras pegadas
stability_relative.plot(kind='bar', stacked=True, figsize=(10, 5), width=1.0)

# Etiquetas y título
plt.title('Estabilidad de los nodos del árbol de decisión mes a mes (Frecuencias Relativas)')
plt.xlabel('Mes')
plt.ylabel('Proporción de observaciones')
plt.legend(title='Nodo', bbox_to_anchor=(1.05, 1), loc='upper left')

# Ajustar el gráfico
plt.tight_layout()

# Mostrar el gráfico
plt.show()
     

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5. Árboles interactivos

# COMMAND ----------

pd.set_option('display.precision', 3)
pd.set_option('display.float_format', '{:.3f}'.format)

# COMMAND ----------

# Define the variables to test
variables = ['rat_pas_act_meanprev6_ant_per_med', 'mtoprincipalsol_rat_avg6_avg12_zn_pastrx_med', 'mtosaldopromediovigsol_1000_countprev12_ant_per_deu90k_med', 'mtocuotapresunta_meanprev12_seg_ratio']


# COMMAND ----------

#variables = features
X_train['fad_t'] = y_train_t


# COMMAND ----------


# Get results and plot with the desired number of bins
num_bins = 50  # You can adjust the number of bins here
results_df = plot_best_regression_variable(X_train, variables, 'fad_t', num_bins)
results_df

# COMMAND ----------


plot_best_regression_variable(X_train, variables, 'fad_t', 100)


# COMMAND ----------

node_1 = X_train[X_train.mtocuotapresunta_meanprev12_seg_ratio <= 0.263]
node_2 = X_train[X_train.mtocuotapresunta_meanprev12_seg_ratio > 0.263]
node_3 = X_train[X_train.mtocuotapresunta_meanprev12_seg_ratio.isnull()]


# COMMAND ----------

plot_best_regression_variable(node_1, variables, 'fad_t', 100)

