# Databricks notebook source
# MAGIC %%capture
# MAGIC %pip install openpyxl

# COMMAND ----------

import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))
from utils import *
from write_to_storage import *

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

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_final').withColumn('CODMES_PROD', F.col('CODCOSECHA')).drop('CODCOSECHA')

keys1 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_trieshp_001.t10581_md_relclientedl').select('CODCLAVECIC', 'CODINTERNOCOMPUTACIONAL', F.col('CODCLAVEUNICOCLIDL').alias('CODCLAVEUNICOCLI')).distinct()
keys2 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_trieshp_001.t10581_md_relcodclaveopectadl').select(F.col('CODCLAVECTADL').alias('CODCLAVECTA'), 'CODCLAVEOPECTA').distinct()

dfRes =    df.join(keys1, on = ['CODCLAVECIC'], how = 'left')
dfRes = dfRes.join(keys2, on = ['CODCLAVEOPECTA'], how = 'left')


# COMMAND ----------


###############################################################################################################################################

# Segmento Informativo
df_seg = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_segmentacionpyme_vu.hm_segmentoinformativopyme')\
							.select('CODMES', 'CODINTERNOCOMPUTACIONAL', 'flgpasmay100may6u12',
								    'flgabonomay100may6u12', 'flgrccmay1000may6u12').withColumn('CODMES_PROD', add_codmes_spark('CODMES', +2)).drop('CODMES')

dfRes = dfRes.join(df_seg, on = ['CODMES_PROD', 'CODINTERNOCOMPUTACIONAL'], how = 'left_outer')
       
###############################################################################################################################################

# Modulo Pasivos
mod_pas = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_apppyme_vu.hm_scoreappbasepymemodulopasivo')
mod_pas = mod_pas.withColumn('CODMES_PROD', add_codmes_spark('codmes', +2)).drop('codmes')
mod_pas = mod_pas.select('CODMES_PROD', 'codinternocomputacional', F.col('numpdcliapppymemodpas').alias('PD_PAS'))
dfRes = dfRes.join(mod_pas, on = ['CODMES_PROD', 'CODINTERNOCOMPUTACIONAL'], how = 'left_outer')

# Modulo RCC
mod_rcc = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_apppyme_vu.hm_scoreappbasepymemodulorcc')
mod_rcc = mod_rcc.withColumn('CODMES_PROD', add_codmes_spark('codmes', +2)).drop('codmes')
mod_rcc = mod_rcc.select('CODMES_PROD', 'codinternocomputacional', F.col('numpdapppymemodrcc').alias('PD_RCC'))
dfRes = dfRes.join(mod_rcc, on = ['CODMES_PROD', 'CODINTERNOCOMPUTACIONAL'], how = 'left_outer')

# Modulo Demo
mod_dem = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_apppyme_vu.hm_scoreappbasepymemodulodemografico')
mod_dem = mod_dem.withColumn('CODMES_PROD', add_codmes_spark('codmes', +2)).drop('codmes')
mod_dem = mod_dem.select('CODMES_PROD', 'codinternocomputacional', F.col('numpdcliapppymemoddem').alias('PD_DEM'))
dfRes = dfRes.join(mod_dem, on = ['CODMES_PROD', 'CODINTERNOCOMPUTACIONAL'], how = 'left_outer')

# Modulo Cliente
mod_ml = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_apppyme_vu.hm_scoreappbasepymemodulocliente')
mod_ml = mod_ml.withColumn('CODMES_PROD', add_codmes_spark('codmes', +2)).drop('codmes')
mod_ml = mod_ml.select('CODMES_PROD', 'codinternocomputacional', F.col('numpdapppymemodcli').alias('PD_ML'))
dfRes = dfRes.join(mod_ml,  on = ['CODMES_PROD', 'CODINTERNOCOMPUTACIONAL'], how = 'left_outer')



# COMMAND ----------


reenganche = spark.table('catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.hm_ventasalpha').where("producto = 'ALPHA'")
reenganche = reenganche.filter(F.col('flgreenganche') == 1)

reenganche = reenganche.select(F.col('CODMES').cast('int').alias('CODMES_PROD'), 
                               F.col('codclavecta').cast('int'),
                               F.lit(1).alias('FLG_REENGANCHE'))

dfRes2 = dfRes.join(reenganche, on = ['CODMES_PROD', 'CODCLAVECTA'], how = 'left_outer')
dfRes2 = dfRes2.withColumn('FLG_REENGANCHE', F.when(F.col('FLG_REENGANCHE') == 1, 1).otherwise(0))


# COMMAND ----------

# VARIABLES PASIVOS

dfPas = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_pasivos_saldos_prod')
dfPas = dfPas.withColumn('CODMES_PROD', add_codmes_spark('CODMES', +2))

dfPas = dfPas.select('CODMES_PROD', 'CODINTERNOCOMPUTACIONAL',
                     'MTOSALDOPROMEDIOVIGSOL_meanPrev12',
                     'MTOSALDOPROMEDIOVIGSOL_1000_countPrev6')

dfPas = dfPas.toDF(*['expPas_' + colName if not colName.upper() in ['CODMES_PROD', 'CODINTERNOCOMPUTACIONAL'] else colName.upper() for colName in dfPas.columns])

dfRes2 = dfRes2.join(dfPas, on = ['CODMES_PROD','CODINTERNOCOMPUTACIONAL'], how = 'left_outer')


# COMMAND ----------

dfAbonos = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_transacciones_evolucion_prod')
dfAbonos = dfAbonos.withColumn('CODMES_PROD', add_codmes_spark('CODMES', +2))
dfAbonos = dfAbonos.select('CODMES_PROD','CODINTERNOCOMPUTACIONAL',
                           'MTOTOTALABONOS_meanPrev12',
                           'MTOTOTALTRX_meanPrev12')

dfAbonos = dfAbonos.toDF(*['trxPas_' + colName if not colName.upper() in ['CODMES_PROD','CODINTERNOCOMPUTACIONAL'] else colName.upper() for colName in dfAbonos.columns])

dfRes2 = dfRes2.join(dfAbonos, on = ['CODMES_PROD','CODINTERNOCOMPUTACIONAL'], how = 'left_outer')


# COMMAND ----------

dfSunat = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_modelogestion_vu.hm_contribuyentesunatpyme')
dfSunat = dfSunat.select('CODMES', 'CODCLAVEUNICOCLI', 'CTDMESANTIGUEDADEMP', F.col('DESTIPCONTRIBUYENTE').alias('TIPCONTRIBUYENTE'), F.col("fecinicioactividad").alias("FECINICIOACTIVIDADES"))

tercera = [
    'PERSONA NATURAL CON EMP. UNIPERS.',
    'SOCIEDAD CONYUGAL CON EMP. UNIPERS.',
    'EMPRESA INDIVIDUAL DE RESP. LTDA',
    'SOCIEDAD ANONIMA',
    'SOC.COM.RESPONS. LTDA',
    'SOCIEDAD ANONIMA ABIERTA',
    'SOCIEDAD ANONIMA CERRADA',
    'UNIVERS. CENTROS EDUCAT. Y CULT.',
    'SOCIEDAD EN COMANDITA SIMPLE',
    'SOCIEDAD COLECTIVA',
    'SOCIEDAD EN COMANDITA POR ACCIONES',
    'SOCIEDAD CIVIL'
    ]
    

dfSunat = dfSunat.select('*',\
                             when(col('TIPCONTRIBUYENTE').isin(tercera), 'TERCERA').otherwise(when((col('TIPCONTRIBUYENTE').isin('SIN SUNAT')) | 
                                                                                                        (col('TIPCONTRIBUYENTE').isNull()),'SIN SUNAT').otherwise('CUARTA')).alias('sunat_CATEGORIASUNAT'))
dfSunat = dfSunat.withColumn('CODMES_PROD', add_codmes_spark('CODMES', +1)).drop('CODMES')

dfSunat = dfSunat.select('CODMES_PROD', 'CODCLAVEUNICOCLI', 'sunat_CATEGORIASUNAT', 'FECINICIOACTIVIDADES')
dfRes3 = dfRes2.join(dfSunat, ['CODMES_PROD','CODCLAVEUNICOCLI'], 'left_outer')


# COMMAND ----------

write_to_storage_partitioned(
    dfRes3,
    tableName=f"universo_alpha_edgar_inputs",
    partitionField="CODMES_PROD",
    dropOld=True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location=None,
    npart=20)

# COMMAND ----------

res = control_calidad_spark(spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_inputs").drop('FECINICIOACTIVIDADES'), 'CODMES_PROD', features=None).toPandas()
res.to_csv('/Workspace/Users/jcaballerot@bcp.com.pe/2024Q2 - Puntuaciones alpha tobe/calidad_universo_alpha_edgar_inputs.csv')

# COMMAND ----------

reporte_calidad(spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_inputs").drop('FECINICIOACTIVIDADES'), '/Workspace/Users/jcaballerot@bcp.com.pe/2024Q2 - Puntuaciones alpha tobe/calidad_universo_alpha_edgar_inputs.xlsx', "CODMES_PROD")

# COMMAND ----------

# MAGIC %md
# MAGIC # Parte 2

# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_inputs")

# COMMAND ----------

df_rcc2 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_rcc_deudaspymeconsumo_prod')
df_rcc2 = df_rcc2.withColumn('CODMES_PROD', add_codmes_spark('CODMES', +3))
df_rcc2 = df_rcc2.select('CODMES_PROD', 'CODCLAVEUNICOCLI', 'DEUDA_PYMECONS_VIGENTE_1000_countPrev12')

df_rcc2 = df_rcc2.toDF(*['expRCC_' + colName if not colName.upper() in ['CODMES_PROD', 'CODCLAVEUNICOCLI'] else colName.upper() for colName in df_rcc2.columns])
dfRes = df.join(df_rcc2, on = ['CODMES_PROD', 'CODCLAVEUNICOCLI'], how = 'left_outer')

# COMMAND ----------

df_rcc3 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_rcc_deudas_prod')
df_rcc3 = df_rcc3.withColumn('CODMES_PROD', add_codmes_spark('CODMES', +3))
df_rcc3 = df_rcc3.select('CODMES_PROD', 'CODCLAVEUNICOCLI', 'DEUDA_PYME_VIGENTE_meanPrev12')

df_rcc3 = df_rcc3.toDF(*['expRCC_' + colName if not colName.upper() in ['CODMES_PROD', 'CODCLAVEUNICOCLI'] else colName.upper() for colName in df_rcc3.columns])
dfRes   = dfRes.join(df_rcc3, on = ['CODMES_PROD', 'CODCLAVEUNICOCLI'], how = 'left_outer')


# COMMAND ----------

dfRes.columns

# COMMAND ----------

write_to_storage_partitioned(
    dfRes,
    tableName=f"universo_alpha_edgar_inputs2",
    partitionField="CODMES_PROD",
    dropOld=True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location=None,
    npart=20)

# COMMAND ----------

# MAGIC %md
# MAGIC # Parte 3

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_final').withColumn('CODMES_PROD', F.col('CODCOSECHA')).drop('CODCOSECHA')
keys1 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_trieshp_001.t10581_md_relclientedl').select('CODCLAVECIC', 'CODINTERNOCOMPUTACIONAL', F.col('CODCLAVEUNICOCLIDL').alias('CODCLAVEUNICOCLI'), 'CODCLAVECUC').distinct()
dfRes =    df.join(keys1, on = ['CODCLAVECIC'], how = 'left')


# COMMAND ----------

write_to_storage_partitioned(
    dfRes,
    tableName=f"universo_alpha_edgar_inputs2_temp1",
    partitionField="CODMES_PROD",
    dropOld=True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location=None,
    npart=50)

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_final').withColumn('CODMES_PROD', F.col('CODCOSECHA')).drop('CODCOSECHA')

keys1 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_trieshp_001.t10581_md_relclientedl').select('CODCLAVECIC', 'CODCLAVECUC','CODINTERNOCOMPUTACIONAL', F.col('CODCLAVEUNICOCLIDL').alias('CODCLAVEUNICOCLI')).distinct()
keys2 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_trieshp_001.t10581_md_relcodclaveopectadl').select(F.col('CODCLAVECTADL').alias('CODCLAVECTA'), 'CODCLAVEOPECTA').distinct()

dfRes =    df.join(keys1, on = ['CODCLAVECIC'], how = 'left')
dfRes = dfRes.join(keys2, on = ['CODCLAVEOPECTA'], how = 'left')

# COMMAND ----------

write_to_storage_partitioned(
    dfRes,
    tableName=f"universo_alpha_edgar_inputs2_keys",
    partitionField="CODMES_PROD",
    dropOld=True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location=None,
    npart=50)

# COMMAND ----------

creds = set_credentials("T31906")

# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_inputs2_keys")

df_persona = read_oracle_table("bds_v.LCL_MAEPERSONA", **creds) \
                        .select("CODCLAVECUC", "FECNACIMIENTO", "TIPPER").distinct()

dfRes = df.join(df_persona, on="CODCLAVECUC", how="left_outer")


# COMMAND ----------

write_to_storage_partitioned(
    dfRes,
    tableName=f"universo_alpha_edgar_inputs2_temp3",
    partitionField="CODMES_PROD",
    dropOld=True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location=None,
    npart=50)

# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_inputs2_keys")

# MONTO DESEMBOLSADO
df_prestamo = read_oracle_table("ods.md_prestamo", **creds) \
                        .select("CODCLAVEOPECTA", "MTODESEMBOLSADO") \
                        .filter(F.col("FLGREGELIMINADO") == 'N').distinct()

dfRes = df.join(df_prestamo, on=["CODCLAVEOPECTA"], how="inner")


# COMMAND ----------

write_to_storage_partitioned(
    dfRes,
    tableName=f"universo_alpha_edgar_inputs4",
    partitionField="CODMES_PROD",
    dropOld=True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location=None,
    npart=20)

# COMMAND ----------

catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_pasivos_saldos_prod
catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_transacciones_evolucion_prod
catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_modelogestion_vu.hm_contribuyentesunatpyme
catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_apppyme_vu.hm_scorepreaprobacionapppyme
catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_rcc_deudaspymeconsumo_prod



# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_inputs2_temp3")
df.display(5)

# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_inputs4")
df.display(5)
