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

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_pilotos_202405_inputs_estimador_mvp2_2")
sunat = spark.table("catalog_lhcl_prod_bcp.bcp_udv_ext_vu.H_PARTYEMPLEADOSUNAT").select(add_codmes_spark('codmespublicacion', 2).alias('CODMES_PROD'), 
'codclaveunicocli', 'ctdempleado').distinct()
sunat = sunat.groupby('CODMES_PROD', 'codclaveunicocli').agg(F.min(F.col('ctdempleado')).alias('numempleados'))

dfRes = df.join(sunat, on = ['CODMES_PROD', 'codclaveunicocli'], how = 'left')

    

# COMMAND ----------


write_to_storage_partitioned(
    dfRes,
    tableName = "universo_pilotos_202405_features_estimador_mvp2",
    partitionField = "CODMES_PROD",
    dropOld = True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)

# COMMAND ----------

cbc = loadModel('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD MVP2/2Q2024_estimador_fad_mvp2.cbc')
features = cbc.feature_names_
pddf = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_pilotos_202405_features_estimador_mvp2").toPandas()


# COMMAND ----------

cbc_rep = loadModel('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD MVP2/2Q2024_representatividad_fad_mvp2_xgboost.cbc')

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

df_spark = convert_to_spark(pddf, batch_size = 10000)

# COMMAND ----------

df_spark = df_spark.withColumn('CODMODELO', F.lit('MOD-BCP-20657'))


# COMMAND ----------


write_to_storage_partitioned(
    df_spark.select('codmes_prod', 'codclaveunicocli', 'codclavecic', 'codclavecuc', 'prediction_mvp2', 'representatividad_mvp2', 'CODMODELO'),
    tableName = "universo_pilotos_202405_estimador_mvp2_f",
    partitionField = "codmes_prod",
    dropOld = True,
    squad="pilotos", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)

# COMMAND ----------

spark.table("catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.universo_pilotos_202405_estimador_mvp2_f").display(10)

# COMMAND ----------

write_to_storage_partitioned(
   spark.table("catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.temp"),
    tableName = "temp",
    partitionField = "codmes_prod",
    dropOld = True,
    squad="pilotos", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)

# COMMAND ----------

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
  

res = control_calidad_spark(spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_pilotos_202405_estimador_mvp2_f"), 'CODMES_PROD', features=None).toPandas()
res


# COMMAND ----------

res = control_calidad_spark(spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_pilotos_202405_features_estimador_mvp2"), 'CODMES_PROD', features=None).toPandas()
res

  
  

# COMMAND ----------

res.to_csv('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD MVP2/2. Puntuaciones/calidad_universo_pilotos_202405_features', index = 0)


# COMMAND ----------

  
res = control_calidad_spark(spark.table("catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.universo_pilotos_202405_estimador_mvp2_f"), 'CODMES_PROD', features=None).toPandas()
res
res.to_csv('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD MVP2/2. Puntuaciones/calidad_universo_pilotos_202405', index = 0)

