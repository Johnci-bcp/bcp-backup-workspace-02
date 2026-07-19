# Databricks notebook source
# MAGIC %%capture
# MAGIC !pip install catboost

# COMMAND ----------

# MAGIC %%capture
# MAGIC !pip install xgboost

# COMMAND ----------

import catboost
import xgboost
import pickle

# load the model from disk
def loadModel(filename):
  loaded_model = pickle.load(open(filename, 'rb'))
  return loaded_model

from pyspark.sql import SparkSession

def convert_to_spark(df, batch_size):
    # Crear una sesión de Spark
    spark = SparkSession.builder.getOrCreate()

    # Inicializar un DataFrame de Spark vacío
    spark_df = None

    # Convertir el DataFrame de pandas a un DataFrame de Spark en lotes
    for i in range(0, df.shape[0], batch_size):
        temp_df = spark.createDataFrame(df.iloc[i:i+batch_size])
        if spark_df is None:
            spark_df = temp_df
        else:
            spark_df = spark_df.union(temp_df)

    return spark_df


# COMMAND ----------

import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.HM_COSECHAS_ALPHA_features_mvp2_bm2")
sunat = spark.table("catalog_lhcl_prod_bcp.bcp_udv_ext_vu.H_PARTYEMPLEADOSUNAT").select(add_codmes_spark('codmespublicacion', 2).alias('CODMES_PROD'), 
'codclaveunicocli', 'ctdempleado').distinct()
sunat = sunat.groupby('CODMES_PROD', 'codclaveunicocli').agg(F.min(F.col('ctdempleado')).alias('numempleados'))

dfRes = df.join(sunat, on = ['CODMES_PROD', 'codclaveunicocli'], how = 'left')

write_to_storage_partitioned(
    dfRes,
    tableName = "HM_COSECHAS_ALPHA_features_mvp2_cld",
    partitionField = "CODMES_PROD",
    dropOld = True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)
    

# COMMAND ----------

# MAGIC %%time
# MAGIC cbc = loadModel('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD/2Q2024_estimador_fad_mvp2.cbc')
# MAGIC features = cbc.feature_names_
# MAGIC pddf = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.HM_COSECHAS_ALPHA_features_mvp2_cld").toPandas()

# COMMAND ----------

cbc_rep = loadModel('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD/2Q2024_representatividad_fad_mvp2_xgboost.cbc')

variables_modelo_representatividad = [
'MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12_AGGSUM',
'MTOSALDOPROMEDIOVIGSOL_1000_countPrev12_ANT_PER_Deu90k_med',
'can_mto_tmo_tot_sol_prm_u9m',
'MTOCUOTAPRESUNTA_meanPrev12_SEG_ratio',
'rcc_mto_sld_py2_med_u12',
'isav_mto_opea_sav_ahs_prm_u12',
'MTOPRINCIPALSOL_rat_avg6_avg12_ZN_PASTRX_med']

# COMMAND ----------

diccionario1 = {elemento: elemento.lower() for elemento in features}
for x in features:
    pddf[x] = pddf[diccionario1[x]]

pddf['prediction_mvp2'] = np.exp(cbc.predict(pddf[cbc.feature_names_]))
pddf["prediction_mvp2"] = pd.to_numeric(pddf.prediction_mvp2)


# COMMAND ----------

diccionario2 = {elemento: elemento.lower() for elemento in variables_modelo_representatividad}
for x in variables_modelo_representatividad:
    pddf[x] = pd.to_numeric(pddf[diccionario2[x]])


# COMMAND ----------

probabilidades = cbc_rep.predict_proba(pddf[variables_modelo_representatividad])
probabilidad_clase_1 = probabilidades[:, 1]

pddf["representatividad_mvp2"] = probabilidad_clase_1


# COMMAND ----------

pddf.head()

# COMMAND ----------

pddf.shape

# COMMAND ----------

df_spark = spark.createDataFrame(pddf)

write_to_storage_partitioned(
    df_spark.select('codmes_prod', 'codclaveunicocli', 'codclavecic', 'codclavecuc', 'prediction_mvp2', 'representatividad_mvp2'),
    tableName = "HM_COSECHAS_ALPHA_estimador_mvp2",
    partitionField = "codmes_prod",
    dropOld = True,
    squad="pilotos", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)
    

# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.HM_COSECHAS_ALPHA_estimador_mvp2")


# COMMAND ----------

df.groupby('codmes_prod').count().sort('codmes_prod').toPandas().tail()

# COMMAND ----------


df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.universo_202405_estimador_mvp2")
df.columns
