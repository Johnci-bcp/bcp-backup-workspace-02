# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_pilotos_segmentado_202406').select('codmes_prod', 'codclavecuc', 'codclavecic')
keys = spark.table('catalog_lhcl_prod_bcp.bcp_edv_mmgr.mm_clavegeneradacuc_cruce_unicos').distinct()
df = df.join(keys, on = 'codclavecuc', how = 'left')


# COMMAND ----------


df1 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_mmgr.hm_matrizdeudorrccconsumo").select(add_codmes_spark('codmes', +1).alias('codmes_prod'), 'codclaveunicocli',
'rcc_mto_rdv_con_prm_u9m', 
'rcc_ctd_deu_con_ba_prm_u6m')

df2 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_mmgr.hm_matrizdeudorrccotroconcepto").select(add_codmes_spark('codmes', +1).alias('codmes_prod'), 'codclaveunicocli',
'rcc_ctd_ent_nbm_prm_u9m', 
'rcc_ctd_gar_frq_u3m')

df3 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_mmgr.hm_matrizdeudorrccproducto").select(add_codmes_spark('codmes', +1).alias('codmes_prod'), 'codclaveunicocli',
'rcc_pct_deu_npym_deu_tot_rt_u12', 'rcc_ctd_mes_act_sf_buen_mal_1000_u12')


# COMMAND ----------

dfRes =    df.join(df1, on = ['codmes_prod', 'codclaveunicocli'], how = 'left')
dfRes = dfRes.join(df2, on = ['codmes_prod', 'codclaveunicocli'], how = 'left')
dfRes = dfRes.join(df3, on = ['codmes_prod', 'codclaveunicocli'], how = 'left')


# COMMAND ----------


write_to_storage_partitioned(
    dfRes,
    tableName = "hm_pilotos_segmentado_202406_rcc_features",
    partitionField = "codmes_prod",
    dropOld = True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)

# COMMAND ----------

spark.table("catalog_lhcl_prod_bcp.bcp_edv_mmgr.hm_matrizdeudorrccconsumo").groupby('codmes').count().sort('codmes').toPandas().tail()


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
  

# COMMAND ----------

spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_pilotos_segmentado_202406_rcc_features").display(10)

# COMMAND ----------


  
res = control_calidad_spark(spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_pilotos_segmentado_202406_rcc_features"), 'codmes_prod', features=None).toPandas()


# COMMAND ----------

res
