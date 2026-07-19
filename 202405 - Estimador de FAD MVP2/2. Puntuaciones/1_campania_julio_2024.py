# Databricks notebook source
# MAGIC %%capture
# MAGIC !pip install catboost

# COMMAND ----------

# MAGIC %%capture
# MAGIC !pip install xgboost

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))
sys.path.append(os.path.abspath('/Workspace/Users/rodrigoaasencios@bcp.com.pe/PROCESOS_RECURRENTES/'))

from utils import *
from write_to_storage import *
from data_qa import data_quality_assurance

# COMMAND ----------

today = get_utc_lima()
CODMES_PROCESO = f"{today.year}{today.month:02d}"
CODMES_RCC     = add_codmes(CODMES_PROCESO, -2)
CODMES_BCP     = add_codmes(CODMES_PROCESO, -1)
CODMES_PROD    = add_codmes(CODMES_PROCESO, +1)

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

df_univ = spark.table("catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.hm_universopilotos").filter(F.col("CODMES_PROCESO") == CODMES_PROCESO)
df_univ = df_univ.withColumn("CODMES_PROD", add_codmes_spark("CODMES_PROCESO", +1))

# COMMAND ----------

df_mtz1 = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matrizmovimientocargopasivo')\
                .filter(F.col("CODMES") == CODMES_BCP)\
                .select(
                    'codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'),
                    'isav_tkt_opec_pago_srv_prm_p6m', 'isav_tkt_opec_trnf_prm_p6m', 'isav_tkt_opec_pago_srv_sol_prm_u6m'
                )


df_mtz2  = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matrizmovimientopasivo')\
                .filter(F.col("CODMES") == CODMES_BCP)\
                .select('codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'isav_mto_opea_sav_ahs_prm_u12')


df_mtz3  = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matriztransaccioncanal')\
                .filter(F.col("CODMES") == CODMES_BCP)\
                .select(
                    'codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'),
                    'can_mto_tmo_tot_sol_prm_u9m', 'can_tkt_tmo_tot_prm_u9m', 'can_tkt_tmo_tot_dig_prm_u12'
                )


df_mtz4  = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matriztransaccionventanilla')\
                .filter(F.col("CODMES") == CODMES_BCP)\
                .select('codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'can_mto_tmo_ven_sol_prm_u12')


df_mtz5  = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matriztransaccionbancamovil')\
                .filter(F.col("CODMES") == CODMES_BCP)\
                .select('codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'can_mto_tmo_bmo_prm_u3m')


df_mtz6  = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matriztransaccioncajero')\
                .filter(F.col("CODMES") == CODMES_BCP)\
                .select('codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'can_tkt_tmo_atm_ret_prm_u9m')


df_mtz7  = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matriztransaccionpos')\
                .filter(F.col("CODMES") == CODMES_BCP)\
                .select('codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'pos_tkt_trx_td_prm_u9m')


df_mtz8  = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matriztransaccionposmacrogiro')\
                .filter(F.col("CODMES") == CODMES_BCP)\
                .select('codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'pos_mto_trx_g25_prm_u9m')


df_mtz9  = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matriztransaccioncanalpagotransferencia')\
                .filter(F.col("CODMES") == CODMES_BCP)\
                .select('codclaveunicocli', add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'can_ctd_tmo_tot_trf_dig_prm_u3m')


df_mtz10 = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matrizdeudorrccpyme')\
                .filter(F.col("CODMES") == CODMES_BCP)\
                .select(F.col('codunicocli').alias("codclaveunicocli"), add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'rcc_mto_sld_py2_med_u12')

df_univ = df_univ.join(df_mtz1, on=["CODCLAVEUNICOCLI", "CODMES_PROD"], how="left")\
                .join(df_mtz2, on=["CODCLAVEUNICOCLI", "CODMES_PROD"], how="left")\
                .join(df_mtz3, on=["CODCLAVEUNICOCLI", "CODMES_PROD"], how="left")\
                .join(df_mtz4, on=["CODCLAVEUNICOCLI", "CODMES_PROD"], how="left")\
                .join(df_mtz5, on=["CODCLAVEUNICOCLI", "CODMES_PROD"], how="left")\
                .join(df_mtz6, on=["CODCLAVEUNICOCLI", "CODMES_PROD"], how="left")\
                .join(df_mtz7, on=["CODCLAVEUNICOCLI", "CODMES_PROD"], how="left")\
                .join(df_mtz8, on=["CODCLAVEUNICOCLI", "CODMES_PROD"], how="left")\
                .join(df_mtz9, on=["CODCLAVEUNICOCLI", "CODMES_PROD"], how="left")\
                .join(df_mtz10, on=["CODCLAVEUNICOCLI", "CODMES_PROD"], how="left")

# COMMAND ----------

df1 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_rcc_featurescosechas_prod')\
            .filter(F.col("CODMES") == CODMES_RCC)\
            .select(add_codmes_spark('CODMES', +3).alias('CODMES_PROD'),'CODCLAVEUNICOCLI', F.col('MONTO_COSECHA_PYME_meanPrev12').cast('float'))

df2 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_rcc_evoluciondeudas_prod')\
            .filter(F.col("CODMES") == CODMES_BCP)\
            .select(add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'CODCLAVEUNICOCLI' , F.col('dec_var_DEUDA_PYME_meanPrev12').cast('float'))


df3 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_varsrelacionados_estimador_fad')\
        .filter(F.col("CODMES") == CODMES_BCP)\
        .select(add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'CODCLAVEUNICOCLI', 'MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12_AGGSUM')


df4 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_transacciones_evolucion_prod')\
            .filter(F.col("CODMES") == CODMES_BCP)\
            .select(add_codmes_spark('CODMES', +2).alias('CODMES_PROD'), 'CODINTERNOCOMPUTACIONAL', 'MTOTOTALABONOS_NUMABONOS_rat_avg12_avg12')


df_univ = df_univ.join(df1, on=["CODCLAVEUNICOCLI", "CODMES_PROD"], how="left")\
                .join(df2, on=["CODCLAVEUNICOCLI", "CODMES_PROD"], how="left")\
                .join(df3, on=["CODCLAVEUNICOCLI", "CODMES_PROD"], how="left")\
                .join(df4, on=["CODINTERNOCOMPUTACIONAL", "CODMES_PROD"], how="left")

# COMMAND ----------

"""
PARA LAS CONVOLUCIONES DE MIGUE SE ESTA USANDO EL DESFASE DE -3 PORQUE NO SE PUDIERON ACTUALIZAR A TIEMPO
"""


geo = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.GeoVar_202301_v3c')\
        .select('CODCLAVECIC', 'GEO_NCC_CUOTA_TCK_AE', 'GEO_C3k_CUOTA_SUM', 'GEO_NT_FPAS6_TCK')


conv1 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_deuda_group_conv_med_imp")\
            .select(
                add_codmes_spark('CODMES',   +3).alias('CODMES_PROD'), 'CODCLAVECUC',
                'RAT_PAS_ACT_meanPrev6_ANT_PER_med', 'MTOPRINCIPALSOL_rat_avg6_avg12_ZN_PASTRX_med'
            )

conv2 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_pasivos_group_conv_med_imp")\
            .select(
                add_codmes_spark('CODMES', +3).alias('CODMES_PROD'), 'CODCLAVECUC',
                'MTOSALDOPROMEDIOVIGSOL_1000_countPrev12_ANT_PER_Deu90k_med'
            )

conv3 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_deuda_group_conv_rel_imp")\
            .select(
                add_codmes_spark('CODMES', +3).alias('CODMES_PROD'), 'CODCLAVECUC',
                'MTOCUOTAPRESUNTA_meanPrev12_SEG_ratio', 'MTOCUOTAPRESUNTA_ANT_REN_ratio'
            )


df_univ = df_univ.join(geo, on="CODCLAVECIC", how="left")\
                .join(conv1, on=["CODCLAVECUC", "CODMES_PROD"], how="left")\
                .join(conv2, on=["CODCLAVECUC", "CODMES_PROD"], how="left")\
                .join(conv3, on=["CODCLAVECUC", "CODMES_PROD"], how="left")

# COMMAND ----------

"""
sunat = spark.table("catalog_lhcl_prod_bcp.bcp_udv_ext_vu.H_PARTYEMPLEADOSUNAT")\
            .select(add_codmes_spark('codmespublicacion', 2).alias('CODMES_PROD'),
                    'codclaveunicocli', 'ctdempleado').distinct()
        
sunat = sunat.groupby('CODMES_PROD', 'codclaveunicocli').agg(F.min(F.col('ctdempleado')).alias('numempleados'))
"""

df_sunat = spark.table("catalog_lhcl_prod_bcp.bcp_udv_ext_vu.m_partyempleadosunat")\
                .filter((F.col("CODMESPUBLICACION") == CODMES_BCP) & (F.col("CTDEMPLEADO").isNotNull()))\
                .groupby("CODCLAVEUNICOCLI", "CODMESPUBLICACION")\
                .agg(F.min("CTDEMPLEADO").alias("NUMEMPLEADOS"))
df_sunat = df_sunat.withColumn("CODMES_PROD", add_codmes_spark("CODMESPUBLICACION", +2)).drop("CODMESPUBLICACION")

df_res = df_univ.join(df_sunat, on = ['CODMES_PROD', 'CODCLAVEUNICOCLI'], how = 'left')

# COMMAND ----------

write_to_storage_partitioned(
    df_res,
    # tableName = "universo_pilotos_202405_features_estimador_mvp2",
    tableName = "universo_pilotos_features_estimador_mvp2",
    partitionField = "CODMES_PROD",
    dropOld = False,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)

# COMMAND ----------

# MAGIC %md
# MAGIC #### QA DATOS

# COMMAND ----------

lst_features = [
    'codmes_prod', 'geo_ncc_cuota_tck_ae', 'geo_c3k_cuota_sum', 'geo_nt_fpas6_tck',
    'isav_tkt_opec_pago_srv_prm_p6m', 'isav_tkt_opec_trnf_prm_p6m', 'isav_tkt_opec_pago_srv_sol_prm_u6m',
    'isav_mto_opea_sav_ahs_prm_u12', 'can_mto_tmo_tot_sol_prm_u9m', 'can_tkt_tmo_tot_prm_u9m',
    'can_tkt_tmo_tot_dig_prm_u12', 'can_mto_tmo_ven_sol_prm_u12', 'can_mto_tmo_bmo_prm_u3m',
    'can_tkt_tmo_atm_ret_prm_u9m', 'pos_tkt_trx_td_prm_u9m', 'pos_mto_trx_g25_prm_u9m',
    'can_ctd_tmo_tot_trf_dig_prm_u3m', 'rcc_mto_sld_py2_med_u12', 'monto_cosecha_pyme_meanprev12',
    'dec_var_deuda_pyme_meanprev12', 'mtototalcargos_numcargos_rat_avg12_avg12_aggsum',
    'mtototalabonos_numabonos_rat_avg12_avg12', 'rat_pas_act_meanprev6_ant_per_med',
    'mtoprincipalsol_rat_avg6_avg12_zn_pastrx_med', 'mtosaldopromediovigsol_1000_countprev12_ant_per_deu90k_med',
    'mtocuotapresunta_meanprev12_seg_ratio', 'mtocuotapresunta_ant_ren_ratio', 'numempleados'
]

# COMMAND ----------

df_1 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_pilotos_202405_features_estimador_mvp2").select(lst_features)
df_2 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_pilotos_features_estimador_mvp2").select(lst_features)

df_full = df_1.unionByName(df_2)

# COMMAND ----------

reporte_calidad(df_full, "CODMES_PROD")

# COMMAND ----------

# MAGIC %md
# MAGIC #### Puntuacion

# COMMAND ----------

'''
cbc = loadModel('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD MVP2/2Q2024_estimador_fad_mvp2.cbc')
features = cbc.feature_names_
pddf = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_pilotos_features_estimador_mvp2")\
            .filter(F.col("CODMES_PROD") == CODMES_PROD).distinct().toPandas()
'''

# COMMAND ----------

cbc = loadModel('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD MVP2/2Q2024_estimador_fad_mvp2.cbc')
cbc_rep = loadModel('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD MVP2/2Q2024_representatividad_fad_mvp2_xgboost.cbc')

# COMMAND ----------

lst_full = list(set(lst_keys + features + variables_modelo_representatividad))
lst_full.sort()
lst_full

# COMMAND ----------

lst_keys = ['CODMES_PROD', 'codclaveunicocli']

features = cbc.feature_names_

variables_modelo_representatividad = [
    'MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12_AGGSUM',
    'MTOSALDOPROMEDIOVIGSOL_1000_countPrev12_ANT_PER_Deu90k_med',
    'can_mto_tmo_tot_sol_prm_u9m',
    'MTOCUOTAPRESUNTA_meanPrev12_SEG_ratio',
    'rcc_mto_sld_py2_med_u12',
    'isav_mto_opea_sav_ahs_prm_u12',
    'MTOPRINCIPALSOL_rat_avg6_avg12_ZN_PASTRX_med'
]


df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_pilotos_features_estimador_mvp2")\
            .filter(F.col("CODMES_PROD") == CODMES_PROD)\
            .select(list(set(lst_keys + features + variables_modelo_representatividad)))\
            .distinct()

pddf = decimal_to_double(df).toPandas()

# COMMAND ----------

pddf['prediction_mvp2'] = np.exp(cbc.predict(pddf[features]))
pddf["prediction_mvp2"] = pd.to_numeric(pddf.prediction_mvp2)

# COMMAND ----------

'''
diccionario2 = {elemento: elemento.lower() for elemento in variables_modelo_representatividad}
for x in variables_modelo_representatividad:
    pddf[x] = pd.to_numeric(pddf[diccionario2[x]])
'''

# COMMAND ----------

probabilidades = cbc_rep.predict_proba(pddf[variables_modelo_representatividad])
probabilidad_clase_1 = probabilidades[:, 1]

pddf["representatividad_mvp2"] = probabilidad_clase_1

# COMMAND ----------

df_spark = spark.createDataFrame(pddf[['CODMES_PROD', 'codclaveunicocli', 'prediction_mvp2', 'representatividad_mvp2']])

# COMMAND ----------

"""
df_spark = convert_to_spark(pddf, batch_size = 10000)
"""

# COMMAND ----------

df_spark = df_spark.withColumn('CODMODELO', F.lit('MOD-BCP-20657'))

# COMMAND ----------


write_to_storage_partitioned(
    df_spark,
    tableName = "universo_pilotos_estimador_mvp2",
    partitionField = "codmes_prod",
    dropOld = False,
    squad="pilotos", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)

# COMMAND ----------

lst_features = ['CODMES_PROD', 'codclaveunicocli', 'prediction_mvp2', 'representatividad_mvp2']

df_1 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.universo_pilotos_202405_estimador_mvp2_f").select(lst_features)
df_2 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.universo_pilotos_estimador_mvp2").select(lst_features)

df_full = df_1.unionByName(df_2)

# COMMAND ----------

df_full.groupby("CODMES_PROD")\
.agg(
    F.count("CODMES_PROD").alias("N"),
    F.round(F.mean("prediction_mvp2"), 2).alias("PRED Mean"),
    F.round(F.expr("percentile(prediction_mvp2, array(0.25))")[0], 2).alias("PRED %25"),
    F.round(F.expr("percentile(prediction_mvp2, array(0.50))")[0], 2).alias("PRED %50"),
    F.round(F.expr("percentile(prediction_mvp2, array(0.75))")[0], 2).alias("PRED %75"),
    F.round(F.mean("representatividad_mvp2"), 2).alias("REP Mean"),
    F.round(F.expr("percentile(representatividad_mvp2, array(0.25))")[0], 2).alias("REP %25"),
    F.round(F.expr("percentile(representatividad_mvp2, array(0.50))")[0], 2).alias("REP %50"),
    F.round(F.expr("percentile(representatividad_mvp2, array(0.75))")[0], 2).alias("REP %75"),
).sort("CODMES_PROD").display()

# COMMAND ----------

sdf = spark.table("catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.universo_pilotos_estimador_mvp2").pandas_api()

# COMMAND ----------

sdf["prediction_mvp2"].hist(bins=50)
