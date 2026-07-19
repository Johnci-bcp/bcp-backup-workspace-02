# Databricks notebook source
!pip3 install catboost

# COMMAND ----------

import pickle
import catboost
import pandas as pd

loaded_model = pickle.load(open('/Workspace/Users/jcaballerot@bcp.com.pe/data/tuned_model_pas.cbc', 'rb'))

# COMMAND ----------

pd.DataFrame({'feature': loaded_model.feature_names_,
              'weight': loaded_model.feature_importances_}).sort_values('weight', ascending=False)
