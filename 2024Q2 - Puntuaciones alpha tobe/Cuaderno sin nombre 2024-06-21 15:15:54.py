# Databricks notebook source
def control_calidad_spark(df, llave_temporal, features=None):
    # Si no se especifican características, usar todas las columnas del DataFrame (excepto la llave temporal)
    if features is None:
        features = [col for col in df.columns if col != llave_temporal]
 
    # Crear una lista vacía para almacenar los resultados
    resultados = []
 
    # Para cada columna en la lista de características
    for columna in features:
        # Calcular la media, máximo, mínimo y porcentaje de missings
        media = df.groupby(llave_temporal).agg(F.mean(columna).alias('media'))
        maximo = df.groupby(llave_temporal).agg(F.max(columna).alias('maximo'))
        minimo = df.groupby(llave_temporal).agg(F.min(columna).alias('minimo'))
        missings = df.withColumn('is_null', F.when(F.col(columna).isNull(), 1).otherwise(0)).groupby(llave_temporal).agg(F.mean('is_null').alias('porcentaje_missings'))
 
        # Crear un DataFrame temporal con los resultados
        temp = media.join(maximo, on=llave_temporal).join(minimo, on=llave_temporal).join(missings, on=llave_temporal)
        temp = temp.withColumn('variable', F.lit(columna))
 
        # Añadir los resultados a la lista de resultados
        resultados.append(temp)
 
    # Concatenar todos los DataFrames de resultados
    resultados_df = resultados[0]
    for res in resultados[1:]:
        resultados_df = resultados_df.union(res)
 
    return resultados_df  
  

# COMMAND ----------

# MAGIC %%capture
# MAGIC %pip install openpyxl

# COMMAND ----------

import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

creds = set_credentials("T31906")

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_inputs2')


# COMMAND ----------

alpha_rccpas = read_oracle_table("T00011.hm_modulotoberccpasivo_apppyme", **creds) \
                         .select("CODMES", "CODINTERNOCOMPUTACIONAL", "PD_CAL_OPT_V2").withColumn('CODMES_PROD', add_codmes_spark('CODMES', +2)).drop('CODMES')

dfRes = df.join(alpha_rccpas, on = ['CODMES_PROD', 'CODINTERNOCOMPUTACIONAL'], how = 'left')


# COMMAND ----------

alpha_pas = read_oracle_table("T00011.hm_modulotobepasivo_apppyme", **creds) \
                      .select("CODMES", "CODINTERNOCOMPUTACIONAL", "PD_CAL_OPT").withColumn('CODMES_PROD', add_codmes_spark('CODMES', +2)).drop('CODMES')

dfRes = dfRes.join(alpha_pas, on = ['CODMES_PROD', 'CODINTERNOCOMPUTACIONAL'], how = 'left')

# COMMAND ----------

write_to_storage_partitioned(
    dfRes,
    tableName=f"universo_alpha_edgar_imps",
    partitionField="CODMES_PROD",
    dropOld=True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location=None,
    npart=20)

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_imps')
df.display(5)

# COMMAND ----------

res = control_calidad_spark(spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_imps").select('CODMES_PROD', 'PD_CAL_OPT_V2', 'PD_CAL_OPT'), 'CODMES_PROD', features=None).toPandas()


# COMMAND ----------

res.to_csv('/Workspace/Users/jcaballerot@bcp.com.pe/2024Q2 - Puntuaciones alpha tobe/universo_alpha_edgar_imps.csv')

# COMMAND ----------


