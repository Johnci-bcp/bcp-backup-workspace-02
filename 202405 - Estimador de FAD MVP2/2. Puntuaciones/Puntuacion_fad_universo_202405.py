# Databricks notebook source
# MAGIC %%capture
# MAGIC !pip install catboost

# COMMAND ----------

import catboost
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

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_202405_features_mvp2_bm2")
sunat = spark.table("catalog_lhcl_prod_bcp.bcp_udv_ext_vu.H_PARTYEMPLEADOSUNAT").select(add_codmes_spark('codmespublicacion', 2).alias('CODMES_PROD'), 
'codclaveunicocli', 'ctdempleado').distinct()
sunat = sunat.groupby('CODMES_PROD', 'codclaveunicocli').agg(F.min(F.col('ctdempleado')).alias('numempleados'))

dfRes = df.join(sunat, on = ['CODMES_PROD', 'codclaveunicocli'], how = 'left')

write_to_storage_partitioned(
    dfRes,
    tableName = "universo_202405_features_mvp2",
    partitionField = "CODMES_PROD",
    dropOld = True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)
    

# COMMAND ----------

# MAGIC %%time
# MAGIC cbc = loadModel('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD/2Q2024_estimador_fad_mvp2.cbc')
# MAGIC features = cbc.feature_names_
# MAGIC

# COMMAND ----------

pddf = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_202405_features_mvp2").toPandas()
pddf.head(10)

# COMMAND ----------

diccionario = {elemento: elemento.lower() for elemento in features}
for x in features:
    pddf[x] = pddf[diccionario[x]]

pddf['prediction_mvp2'] = np.exp(cbc.predict(pddf[cbc.feature_names_]))
pddf["prediction_mvp2"] = pd.to_numeric(pddf.prediction_mvp2)


# COMMAND ----------

pddf.head()

# COMMAND ----------

pddf[['codloteoferta', 'codclaveunicocli', 'codclavecic', 'codclavecuc', 'prediction_mvp2']].head()

# COMMAND ----------

spark_df = convert_to_spark(pddf, batch_size = 10000)

# COMMAND ----------

write_to_storage_partitioned(
    spark_df.select('codloteoferta', 'codclaveunicocli', 'codclavecic', 'codclavecuc', 'prediction_mvp2'),
    tableName = "universo_202405_estimador_mvp2",
    partitionField = "codloteoferta",
    dropOld = True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)

# COMMAND ----------


write_to_storage_partitioned(
    spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_202405_estimador_mvp2"),
    tableName = "universo_202405_estimador_mvp2",
    partitionField = "codloteoferta",
    dropOld = True,
    squad="pilotos", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)
    
