# Databricks notebook source
# MAGIC %%capture
# MAGIC !pip install xgboost

# COMMAND ----------

import xgboost as xgb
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

# MAGIC %%time
# MAGIC cbc = loadModel('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD/2Q2024_representatividad_fad_mvp2_xgboost.cbc')
# MAGIC
# MAGIC variables_modelo_representatividad = [
# MAGIC 'MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12_AGGSUM',
# MAGIC 'MTOSALDOPROMEDIOVIGSOL_1000_countPrev12_ANT_PER_Deu90k_med',
# MAGIC 'can_mto_tmo_tot_sol_prm_u9m',
# MAGIC 'MTOCUOTAPRESUNTA_meanPrev12_SEG_ratio',
# MAGIC 'rcc_mto_sld_py2_med_u12',
# MAGIC 'isav_mto_opea_sav_ahs_prm_u12',
# MAGIC 'MTOPRINCIPALSOL_rat_avg6_avg12_ZN_PASTRX_med']
# MAGIC
# MAGIC

# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_202405_features_mvp2").select(['codloteoferta', 'codclaveunicocli', 'codclavecic', 'codclavecuc'] + [x.lower() for x in variables_modelo_representatividad])
pddf = df.toPandas()


# COMMAND ----------

diccionario = {elemento: elemento.lower() for elemento in variables_modelo_representatividad}
for x in variables_modelo_representatividad:
    pddf[x] = pd.to_numeric(pddf[diccionario[x]])


# COMMAND ----------

probabilidades = cbc.predict_proba(pddf[variables_modelo_representatividad])
probabilidad_clase_1 = probabilidades[:, 1]

pddf["representatividad_mvp2"] = probabilidad_clase_1


# COMMAND ----------

spark_df = convert_to_spark(pddf, batch_size = 10000)

# COMMAND ----------


write_to_storage_partitioned(
    spark_df.select('codloteoferta', 'codclaveunicocli', 'codclavecic', 'codclavecuc', 'representatividad_mvp2'),
    tableName = "universo_202405_estimador_mvp2_representatividad",
    partitionField = "codloteoferta",
    dropOld = True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)

# COMMAND ----------

write_to_storage_partitioned(
    spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_202405_estimador_mvp2_representatividad"),
    tableName = "universo_202405_estimador_mvp2_representatividad",
    partitionField = "codloteoferta",
    dropOld = True,
    squad="pilotos", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)

# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_202405_estimador_mvp2_representatividad")

# COMMAND ----------

df.where("representatividad_mvp2 > 0.5").count()

# COMMAND ----------

df.where("representatividad_mvp2 > 0.4").count()

# COMMAND ----------

df.columns
