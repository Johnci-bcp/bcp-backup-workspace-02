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

df_mtz1 = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matrizmovimientocargopasivo')\
                .select(
                    'codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'),
                    'isav_tkt_opec_pago_srv_prm_p6m', 'isav_tkt_opec_trnf_prm_p6m', 'isav_tkt_opec_pago_srv_sol_prm_u6m'
                )

df_mtz2  = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matrizmovimientopasivo')\
                .select('codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'isav_mto_opea_sav_ahs_prm_u12')

df_mtz3  = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matriztransaccioncanal')\
                .select(
                    'codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'),
                    'can_mto_tmo_tot_sol_prm_u9m', 'can_tkt_tmo_tot_prm_u9m', 'can_tkt_tmo_tot_dig_prm_u12'
                )

df_mtz4  = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matriztransaccionventanilla')\
                .select('codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'can_mto_tmo_ven_sol_prm_u12'
                )

df_mtz5  = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matriztransaccionbancamovil')\
                .select('codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'can_mto_tmo_bmo_prm_u3m'
                )

df_mtz6  = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matriztransaccioncajero')\
                .select('codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'can_tkt_tmo_atm_ret_prm_u9m'
                )

df_mtz7  = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matriztransaccionpos')\
                .select('codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'pos_tkt_trx_td_prm_u9m'
                )

df_mtz8  = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matriztransaccionposmacrogiro')\
                .select('codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'pos_mto_trx_g25_prm_u9m'
                )

df_mtz9  = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matriztransaccioncanalpagotransferencia').\
                select('codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'can_ctd_tmo_tot_trf_dig_prm_u3m'
                )

df_mtz10 = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matrizdeudorrccpyme').\
                select('codinternocomputacional', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'rcc_mto_sld_py2_med_u12'
                )

# COMMAND ----------

df1 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_rcc_featurescosechas_prod')\
            .select(add_codmes_spark('CODMES', +3).alias('CODMES_PROD'),'CODCLAVEUNICOCLI', F.col('MONTO_COSECHA_PYME_meanPrev12').cast('float'))

df2 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_rcc_evoluciondeudas_prod')\
            .select(add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'CODCLAVEUNICOCLI' , F.col('dec_var_DEUDA_PYME_meanPrev12').cast('float'))

df4 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_transacciones_evolucion_prod')\
            .select(add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'CODINTERNOCOMPUTACIONAL', 'MTOTOTALABONOS_NUMABONOS_rat_avg12_avg12')

# COMMAND ----------

"""
CAMBIAR POR INPUT DE ANDREA
"""
df3 = spark.table('bcp_edv_mmgr.hm_varsrelacionados_estimador_202403').select(addCodmesSpark('CODMES', +2).alias('CODMES_PROD'), 'CODCLAVECIC', 'MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12_AGGSUM')

# COMMAND ----------

geo = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.GeoVar_202301_v3c')\
        .select('CODCLAVECIC', 'GEO_NCC_CUOTA_TCK_AE', 'GEO_C3k_CUOTA_SUM', 'GEO_NT_FPAS6_TCK')

"""
conv1 = spark.read.format('parquet').load('/user/bs11250/share/hm_deuda_group_conv_med_imp').select(addCodmesSpark('CODMES',   +3).alias('CODMES_PROD'),'CODCLAVECUC' ,'RAT_PAS_ACT_meanPrev6_ANT_PER_med', 'MTOPRINCIPALSOL_rat_avg6_avg12_ZN_PASTRX_med')
conv2 = spark.read.format('parquet').load('/user/bs11250/share/hm_pasivos_group_conv_med_imp').select(addCodmesSpark('CODMES', +2).alias('CODMES_PROD'), 'CODCLAVECUC', 'MTOSALDOPROMEDIOVIGSOL_1000_countPrev12_ANT_PER_Deu90k_med')
conv3 = spark.read.format('parquet').load('/user/bs11250/share/hm_deuda_group_conv_rel_imp').select(addCodmesSpark('CODMES',   +3).alias('CODMES_PROD'), 'CODCLAVECUC', 'MTOCUOTAPRESUNTA_meanPrev12_SEG_ratio', 'MTOCUOTAPRESUNTA_ANT_REN_ratio')
"""


conv1 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_deuda_group_conv_med_imp")\
                .select(
                    addCodmesSpark('CODMES',   +3).alias('CODMES_PROD'), 'CODCLAVECUC',
                    'RAT_PAS_ACT_meanPrev6_ANT_PER_med', 'MTOPRINCIPALSOL_rat_avg6_avg12_ZN_PASTRX_med'
                )

conv2 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_deuda_group_conv_rel_imp")\
            .select(
                addCodmesSpark('CODMES', +3).alias('CODMES_PROD'), 'CODCLAVECUC',
                'MTOSALDOPROMEDIOVIGSOL_1000_countPrev12_ANT_PER_Deu90k_med'
            )

conv3 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_pasivos_group_conv_med_imp")\
            .select(
                addCodmesSpark('CODMES', +3).alias('CODMES_PROD'), 'CODCLAVECUC',
                'MTOCUOTAPRESUNTA_meanPrev12_SEG_ratio', 'MTOCUOTAPRESUNTA_ANT_REN_ratio'
            )

# COMMAND ----------

sunat = spark.table("catalog_lhcl_prod_bcp.bcp_udv_ext_vu.H_PARTYEMPLEADOSUNAT")\
            .select(add_codmes_spark('codmespublicacion', 2).alias('CODMES_PROD'),
                    'codclaveunicocli', 'ctdempleado').distinct()
        
sunat = sunat.groupby('CODMES_PROD', 'codclaveunicocli').agg(F.min(F.col('ctdempleado')).alias('numempleados'))

dfRes = df.join(sunat, on = ['CODMES_PROD', 'codclaveunicocli'], how = 'left')

# COMMAND ----------

write_to_storage_partitioned(
    dfRes,
    tableName = "universo_pilotos_202405_features_estimador_mvp2",
    partitionField = "CODMES_PROD",
    dropOld = False,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)

# COMMAND ----------

cbc = loadModel('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD MVP2/2Q2024_estimador_fad_mvp2.cbc')
features = cbc.feature_names_
pddf = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_pilotos_202405_features_estimador_mvp2").filter(F.col("CODMES_PROD") == ).toPandas()

# COMMAND ----------

cbc_rep = loadModel('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD MVP2/2Q2024_representatividad_fad_mvp2_xgboost.cbc')

variables_modelo_representatividad = [
    'MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12_AGGSUM',
    'MTOSALDOPROMEDIOVIGSOL_1000_countPrev12_ANT_PER_Deu90k_med',
    'can_mto_tmo_tot_sol_prm_u9m',
    'MTOCUOTAPRESUNTA_meanPrev12_SEG_ratio',
    'rcc_mto_sld_py2_med_u12',
    'isav_mto_opea_sav_ahs_prm_u12',
    'MTOPRINCIPALSOL_rat_avg6_avg12_ZN_PASTRX_med'
]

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

"""
write_to_storage_partitioned(
   spark.table("catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.temp"),
    tableName = "temp",
    partitionField = "codmes_prod",
    dropOld = True,
    squad="pilotos", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)
"""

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

