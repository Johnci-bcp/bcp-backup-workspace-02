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

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.pds_altas_wkc')
pddf = df.toPandas()

# COMMAND ----------

pddf['FLG_PD_2'] = -1*(pddf.FLG_PD - 1)

pddf.head()

# COMMAND ----------

features = list(set(pddf.columns) - set(['FLG_PD_2', 'FLG_PD', 'CODCLAVEUNICOCLI', 'CODCLAVECTA', 'CODCLAVECIC', 'CODCLAVEOPECTA', 'CODMES']))

pddf[features] = pddf[features].astype(float)

# COMMAND ----------

features

# COMMAND ----------


train, test = train_test_split(pddf,
                               test_size = 0.2,
                               stratify = pddf.FLG_PD_2,
                               random_state = 123)


# COMMAND ----------

xgb.__version__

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
            train.FLG_PD_2,
            eval_set = [(train[features], train.FLG_PD_2), (test[features], test.FLG_PD_2)],
            verbose = True)

# COMMAND ----------

y_pred = xgboost.predict(test[features])
roc_auc_score(test.FLG_PD_2, y_pred)*2 - 1

# COMMAND ----------


explainer = shap.TreeExplainer(xgboost)
shap_values = explainer.shap_values(test[features])


# COMMAND ----------

shap.initjs()
shap.summary_plot(shap_values, test[features])

# COMMAND ----------

shap.dependence_plot("max_fmpasivo_12_1000", shap_values, test[features])

# COMMAND ----------

shap.dependence_plot("MTOAPROBADO_SOLES_V", shap_values, test[features])
