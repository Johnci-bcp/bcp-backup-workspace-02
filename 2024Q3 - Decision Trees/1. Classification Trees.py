# Databricks notebook source
# MAGIC %run "/Workspace/Users/jcaballerot@bcp.com.pe/2024Q3 - Decision Trees/libs/aux_funs"

# COMMAND ----------


import matplotlib.pyplot as plt
import seaborn as sns

# COMMAND ----------

import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.BD_PARA_JOHNCY')

# COMMAND ----------

pddf = df.select('CODMES', 'CODCLAVEOPECTA', 'MONTO').toPandas()

# COMMAND ----------

pddf.head()

# COMMAND ----------

type(df)

# COMMAND ----------

type(pddf)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1. Preprocesamiento de Datos
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC Cargamos el archivo CSV en un DataFrame de pandas y mostramos las primeras filas para verificar los datos.
# MAGIC
# MAGIC

# COMMAND ----------

pddf = pd.read_csv('/Workspace/Users/jcaballerot@bcp.com.pe/2024Q3 - Decision Trees/data/BD_ALPHA.csv')
pddf = pddf[pddf.CODMES <= 202306]

pddf.head()

# COMMAND ----------

pddf['CODMES_str'] = pddf['CODMES'].astype(str)

# COMMAND ----------

pddf.groupby('CODMES_str').size()


# COMMAND ----------

pddf.DEF12.mean()

# COMMAND ----------


mean_values  = pddf.groupby('CODMES_str').DEF12.mean()
count_values = pddf.groupby('CODMES_str').DEF12.count()


# Crear una figura y un eje
fig, ax1 = plt.subplots(figsize=(8, 4))

ax1.bar(count_values.index, count_values, color='lightgrey', alpha=0.5, label='Materialidad')
ax2 = ax1.twinx()

# Graficar la línea del promedio
sns.lineplot(x=mean_values.index, y=mean_values, ax=ax2, color='blue', label='Average Value', marker='o')

# Etiquetas y título
ax1.set_xlabel('Codmes', fontsize = 10)
ax1.set_ylabel('N', color='grey')
ax2.set_ylabel('Average Value', color='blue')
plt.title('RD por Codmes')

# Ajustar la escala y los límites si es necesario
ax1.set_ylim(0, 1800)
ax2.set_ylim(0, 0.3)

ax1.tick_params(axis='y', labelsize=8)
ax2.tick_params(axis='y', labelsize=8)

ax1.set_xticks(mean_values.index)
ax1.set_xticklabels(mean_values.index, fontsize=6, rotation=90) 

# Mostrar leyendas
ax1.legend(loc='upper left')
ax2.legend(loc='upper right')

# Mostrar el gráfico
plt.show()

# COMMAND ----------


# Cargar seaborn
import seaborn as sns


# COMMAND ----------


# Analizando el target
sns.set(style="whitegrid", color_codes = True)
sns.set(rc={'figure.figsize':(8, 4)})
sns.countplot(x = 'DEF12', data = pddf, palette = 'hls')

# COMMAND ----------

features = [
 'MONTO',
 'MTO_DEURCCVIG',
 'MTO_DEURCCVIG_AVGU12',
 'R_MTODEURCCVIG_AVGU06_AVGU12',
 'MTO_ABODEP',
 'MTO_ABODEP_AVGU12',
 'FRQ_PASPM_GT1000U06',
 'FRQ_PASPM_GT1000U12',
 'MTO_PAS_AVGU03',
 'MTO_PAS_AVGU06',
 'MTO_PAS_AVGU12',
 'R_PASPM_U03U06',
 'R_PASPM_U06U12',
 'MTO_PASFM',
 'MTO_PASFM_AVGU12',
 'R_MTOAPROB_VTAEST',
 'R_MTOAPROB_PASAVGU12',
 'R_MTOAPROB_ABODEPAVGU12',
 'R_MTODEUAVGU12_VTAEST',
 'R_MTODEUAVGU12_PASAU12',
 'R_MTODEUAVGU12_ABODEPAU12',
 'MAX_CTDDIAATRASO',
 'MAX_CTDDIAATRASO_U06',
 'MAX_CTDDIAATRASO_NOBCP']

# COMMAND ----------

pddf.head()

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2. Sampling
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC Clase 4

# COMMAND ----------

from sklearn.model_selection import train_test_split

# Definir las variables numéricas y categóricas
features = [
 'MONTO', 'MTO_DEURCCVIG', 'MTO_DEURCCVIG_AVGU12', 'R_MTODEURCCVIG_AVGU06_AVGU12', 'MTO_ABODEP',
 'MTO_ABODEP_AVGU12', 'FRQ_PASPM_GT1000U06', 'FRQ_PASPM_GT1000U12', 'MTO_PAS_AVGU03', 'MTO_PAS_AVGU06',
 'MTO_PAS_AVGU12', 'R_PASPM_U03U06', 'R_PASPM_U06U12', 'MTO_PASFM', 'MTO_PASFM_AVGU12',
 'R_MTOAPROB_VTAEST', 'R_MTOAPROB_PASAVGU12', 'R_MTOAPROB_ABODEPAVGU12', 'R_MTODEUAVGU12_VTAEST',
 'R_MTODEUAVGU12_PASAU12', 'R_MTODEUAVGU12_ABODEPAU12', 'MAX_CTDDIAATRASO', 'MAX_CTDDIAATRASO_U06',
 'MAX_CTDDIAATRASO_NOBCP'
]



# COMMAND ----------


categorical_columns = ['CAT_SUNAT_SUNATRES']


# COMMAND ----------


sns.countplot(x = 'CAT_SUNAT_SUNATRES', data = pddf, palette = 'hls')

# COMMAND ----------

# Definir las características (X) y la variable objetivo (y)
X = pddf[features + categorical_columns]
y = pddf['DEF6']


# COMMAND ----------

# Dividir en conjuntos de entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, 
                                                    test_size=0.3, 
                                                    stratify=pddf[['CODMES', 'DEF6']], 
                                                    random_state=123)

# COMMAND ----------

# Rellenar valores faltantes con la media en las variables numéricas
X_train[features] = X_train[features].fillna(X_train[features].mean())
X_test[features] = X_test[features].fillna(X_train[features].mean())


# COMMAND ----------

!pip3 install category_encoders

# COMMAND ----------

from category_encoders import TargetEncoder

# COMMAND ----------

encoder = TargetEncoder(cols=categorical_columns)
target_encoder = encoder.fit(X_train[categorical_columns], y_train)


# COMMAND ----------

X_train[categorical_columns].head()

# COMMAND ----------

target_encoder.transform(X_train[categorical_columns])

# COMMAND ----------


# Aplicar Target Encoding
encoder = TargetEncoder(cols=categorical_columns)
X_train = encoder.fit_transform(X_train, y_train)
X_test = encoder.transform(X_test)
     

# COMMAND ----------


# Verificar el desbalanceo en el conjunto de entrenamiento
print(y_train.value_counts(normalize=True))
     

import seaborn as sns
sns.set(style="whitegrid", color_codes = True)
sns.set(rc={'figure.figsize':(8,4)})

sns.countplot(x = 'DEF6', data = pddf, palette = 'hls')


# COMMAND ----------

y_train.sum()

# COMMAND ----------

len(y_train) - 729.0

# COMMAND ----------

11264.0/729.0

# COMMAND ----------

from sklearn.tree import DecisionTreeClassifier

# Definir el modelo con class_weight balanceado
clf = DecisionTreeClassifier(max_depth=4,
                             min_samples_leaf=0.05,
                             criterion='entropy',
                             class_weight='balanced',
                             random_state=123)

# Entrenar el modelo
clf.fit(X_train[features], y_train)

# COMMAND ----------

DecisionTreeClassifier?

# COMMAND ----------


from sklearn import tree
import matplotlib.pyplot as plt

# Ajustar el tamaño de la figura
plt.figure(figsize=(60, 20))

# Graficar el árbol de decisión
tree.plot_tree(clf,
               feature_names=features,
               filled=True,
               fontsize=20,  # Ajustar el tamaño de la fuente aquí
               node_ids=True)  # Opcional: añadir IDs a los nodos para referencia

# Mostrar el gráfico
plt.show()

# COMMAND ----------

X_train['node_pred'] = clf.apply(X_train[features])

# COMMAND ----------

X_train.groupby('node_pred').DEF6.mean()

# COMMAND ----------


# Definir los hiperparámetros a buscar
param_grid = {
    'max_depth': [2, 3, 4, 5, 6, 7, 8, 9, 10],
    'min_samples_leaf': [0.01, 0.05, 0.1],
    'criterion': ['gini', 'entropy'],
    'class_weight' : [None, 'balanced']}


# COMMAND ----------


from sklearn.tree import DecisionTreeClassifier

# Definir el modelo con class_weight balanceado
clf = DecisionTreeClassifier(max_depth=5,
                             class_weight='balanced',
                             random_state=123)

# Entrenar el modelo
clf.fit(X_train[features], y_train)

# COMMAND ----------

from sklearn.model_selection import GridSearchCV

from sklearn.tree import DecisionTreeClassifier

# Definir el modelo con class_weight balanceado
clf = DecisionTreeClassifier()

# Realizar el Grid Search con validación cruzada
grid_search = GridSearchCV(clf, param_grid, cv=5, 
                           scoring='roc_auc', n_jobs=-1, verbose=1, return_train_score=True)

grid_search.fit(X_train[features], y_train)

# COMMAND ----------


# Ver los mejores parámetros
print("Mejores parámetros encontrados: ", grid_search.best_params_)

# COMMAND ----------



# Obtener resultados en forma de DataFrame
results = pd.DataFrame(grid_search.cv_results_)
results['overfitting'] = results.mean_train_score - results.mean_test_score
results = results[results.overfitting < 0.02]
results.sort_values(by='mean_test_score', ascending=False)
     

# COMMAND ----------

import pandas as pd
from sklearn.metrics import roc_auc_score

# Obtener los resultados del Grid Search
results = pd.DataFrame(grid_search.cv_results_)

# Calcular el Gini (2 * AUC - 1) para train y test
results['gini_train'] = 2 * results['mean_train_score'] - 1
results['gini_test'] = 2 * results['mean_test_score'] - 1

# Seleccionar las columnas de interés
results_df = results[['param_max_depth', 'param_min_samples_leaf', 'param_min_samples_split',
                      'param_criterion', 'gini_train', 'gini_test']]

# Mostrar la tabla de resultados
results_df.head()

# COMMAND ----------

from sklearn.metrics import accuracy_score

# Predicciones en el conjunto de prueba
y_pred = grid_search.predict(X_test[features])

# Calcular la Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)


# COMMAND ----------


from sklearn.metrics import roc_auc_score

# Calcular AUC
auc = roc_auc_score(y_test, grid_search.predict_proba(X_test[features])[:,1])

# Calcular Gini
gini = 2 * auc - 1
print("Gini:", gini)

