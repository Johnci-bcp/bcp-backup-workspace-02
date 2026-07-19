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

ABFS_ROOT = 'abfs://bcp-edv-fabseg@adlscu1lhclbackp05.dfs.core.windows.net/bcp/edv/fabseg/prod/bcp/edv/data/in'
data = spark.read.format('csv').load(ABFS_ROOT + '/BD_MONITORING/C04.csv', header = True, inferSchema = True)

# COMMAND ----------



# COMMAND ----------

data = data.filter(F.col('CODMES').between(202210, 202309))
pddf = data.toPandas()

features = ['rat_prom_3_6']
#features = ['rat_prom_bcp_3_6']
#features = set(pddf.select_dtypes(include=['number']).columns.tolist()) - set(['target', 'rat_prom_3_6', 'rat_prom_bcp_3_6'])

#pddf['target'] = pddf.rat_prom_3_6.apply(lambda x: 1 if x > 1.25 else 0)
pddf['target'] = pddf.DEF12
ini = len(pddf)
pddf = pddf[(pddf.denominad_bcp_6 > 10_000) & 
            (pddf.SOBREGIRO > 10_000) & 
            (pddf.P_MTODEUDATOTAL2_MED12 < 100000)] 
            
#denominad_bcp_6 < 0 o missing
print(len(pddf)/ ini)
train, test = train_test_split(pddf,
                               test_size = 0.2,
                               stratify = pddf.target,
                               random_state = 123)


# COMMAND ----------

class_weight = len(train[train.target == 0]) / len(train[train.target == 1])

xgboost = xgb.XGBClassifier(learning_rate = 0.01,
                            objective='binary:logistic', 
                            n_estimators = 100,
                            early_stopping_rounds = 10,
                            eval_metric = 'auc',
                            max_depth = 6,
                            min_child_weight = 30,
                            subsample = 0.7,
                            scale_pos_weight=class_weight)

xgboost.fit(train[features],
            train.target,
            eval_set = [(train[features], train.target), (test[features], test.target)],
            verbose = True)

# COMMAND ----------

explainer = shap.TreeExplainer(xgboost)
shap_values = explainer.shap_values(train[features])


# COMMAND ----------

shap.initjs()
shap.summary_plot(shap_values, list(test[features]), max_display=10)

# COMMAND ----------

pd.set_option('display.float_format', lambda x: '%.2f' % x)
train[['SOBREGIRO', 'denominad_bcp_6', 'P_MTODEUDATOTAL2_MED12']].describe()

# COMMAND ----------

shap.dependence_plot("rat_prom_3_6", shap_values, train[features])


# COMMAND ----------

features

# COMMAND ----------

shap.dependence_plot("denominad_bcp_6", shap_values, train[features])
#denominad_bcp_6 < 0 o missing

# COMMAND ----------


shap.dependence_plot("rat_prom_3_6", shap_values, train[features])
#shap.dependence_plot("rat_prom_bcp_3_6", shap_values, train[features])

