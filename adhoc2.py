# Databricks notebook source
import shap

# COMMAND ----------

import xgboost

# COMMAND ----------

print(shap.__version__)
print(xgboost.__version__)

# COMMAND ----------



# COMMAND ----------

!pip install shap scikit-learn pandas

# COMMAND ----------

import xgboost
import shap
import pandas as pd

# Cargar datos (por ejemplo, dataset de diabetes)
X, y = shap.datasets.diabetes()
model = xgboost.train({"learning_rate": 0.01}, xgboost.DMatrix(X, label=y), 100)

# Crear explainer de SHAP
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# COMMAND ----------

# Visualizar un resumen de los valores SHAP
shap.initjs()
shap.summary_plot(shap_values, X)

# COMMAND ----------

# Feature Importance Plot (Global Bar Plot)
shap.initjs()
shap.summary_plot(shap_values, X, plot_type="bar")

# COMMAND ----------

# Visualizar un gráfico de PDP utilizando SHAP para la característica "age"
shap.dependence_plot("age", shap_values, X)

# COMMAND ----------

X
