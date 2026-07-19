# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

df0 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_inputs2").distinct()

df0 = df0.select('CODMES_PROD',
                 'CODCLAVEUNICOCLI',
                 'CODINTERNOCOMPUTACIONAL', 
                 'flgpasmay100may6u12',
                 'flgabonomay100may6u12',
                 'flgrccmay1000may6u12',
                 'PD_PAS',
                 'PD_RCC',
                 'PD_DEM',
                 'PD_ML',
                 'FLG_REENGANCHE',
                 'expPas_MTOSALDOPROMEDIOVIGSOL_meanPrev12',
                 'expPas_MTOSALDOPROMEDIOVIGSOL_1000_countPrev6',
                 'trxPas_MTOTOTALABONOS_meanPrev12',
                 'trxPas_MTOTOTALTRX_meanPrev12',
                 'expRCC_DEUDA_PYME_VIGENTE_meanPrev12',
                 'expRCC_DEUDA_PYMECONS_VIGENTE_1000_countPrev12',
                 'sunat_CATEGORIASUNAT',
                 'FECINICIOACTIVIDADES').distinct()


# COMMAND ----------


df1 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_inputs2_temp3")

df1 = df1.withColumn('CODMES_PROCESO', F.date_sub(F.to_date(F.col('CODMES_PROD').cast("string"),"yyyyMM"), 1))
df1 = df1.withColumn("EDADDEUDOR", F.when(F.col("TIPPER") == "P",
                                          F.months_between(F.col('CODMES_PROCESO'), F.col('FECNACIMIENTO'))))

df1 = df1.withColumn("FLGPERSONERIA", F.when(F.col("TIPPER") == "E", "PJ").otherwise("PN"))

df1 = df1.select('CODMES_PROD', 'CODCLAVEUNICOCLI', 'CODCLAVEOPECTA', 'TIPPER', 'EDADDEUDOR', 'FLGPERSONERIA').distinct()

dfRes = df1.join(df0, on = ['CODMES_PROD', 'CODCLAVEUNICOCLI'], how = 'left')

dfRes = dfRes.withColumn('CODMES_PROCESO', F.date_sub(F.to_date(F.col('CODMES_PROD').cast("string"),"yyyyMM"), 1))
dfRes = dfRes.withColumn('EXPERIENCIAPYME', F.months_between(F.col('CODMES_PROCESO'), F.col('FECINICIOACTIVIDADES')))

dfRes = dfRes.withColumn('SEGMENTOEXPERIENCIA',
                    F.when(((F.col('EDADDEUDOR') >= 420) | (F.col('FLGPERSONERIA')=='PJ')) & 
                           (F.col('EXPERIENCIAPYME') > 60),'ALTA EXPERIENCIA')\
                                          .otherwise(F.lit('BAJA EXPERIENCIA')))
                                      
dfRes = dfRes.drop("CODMES_PROCESO", "FECNACIMIENTO", "FECINICIOACTIVIDADES")



# COMMAND ----------

df2 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_inputs4").select('CODMES_PROD', 'CODCLAVEUNICOCLI', 'CODCLAVEOPECTA', 'MTODESEMBOLSADO').distinct()

dfRes2 = dfRes.join(df2, on = ['CODMES_PROD', 'CODCLAVEUNICOCLI', 'CODCLAVEOPECTA'], how = 'left')


# COMMAND ----------

app = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_apppyme_vu.hm_scorepreaprobacionapppyme').select('codmes', 'codclaveunicocli', 'CAT_ZONA_APP_AGP_F').withColumn('CODMES_PROD', add_codmes_spark('codmes', +2)).drop('codmes')

dfRes3 = dfRes2.join(app, on = ['CODMES_PROD', 'CODCLAVEUNICOCLI'], how = 'left')


# COMMAND ----------


write_to_storage_partitioned(
    dfRes3.distinct(),
    tableName=f"universo_alpha_edgar_inputs_vf",
    partitionField="CODMES_PROD",
    dropOld=True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location=None,
    npart=20)

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_inputs_vf')

dfPas = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_pasivos_saldos_prod')
dfPas = dfPas.withColumn('CODMES_PROD', add_codmes_spark('CODMES', +2))

dfPas = dfPas.select('CODMES_PROD', 'CODINTERNOCOMPUTACIONAL',
                     'MTOSALDOPROMEDIOVIGSOL_1000_countPrev12')

dfPas = dfPas.toDF(*['expPas_' + colName if not colName.upper() in ['CODMES_PROD', 'CODINTERNOCOMPUTACIONAL'] else colName.upper() for colName in dfPas.columns])

dfRes = df.join(dfPas, on = ['CODMES_PROD','CODINTERNOCOMPUTACIONAL'], how = 'left_outer')


# COMMAND ----------

write_to_storage_partitioned(
    dfRes.distinct(),
    tableName=f"universo_alpha_edgar_inputs_vf2",
    partitionField="CODMES_PROD",
    dropOld=True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location=None,
    npart=20)
