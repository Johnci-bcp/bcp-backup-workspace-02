# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/jcaballerot@bcp.com.pe/bcp-coemmgr-monitoring/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

df_defs = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_default_rcc_temp').select('CODMES', 'CODCLAVEUNICOCLI', 'DEF60_PYME_6','DEF60_RCC_6', 'DEF60_PYME_12','DEF60_RCC_12')

# COMMAND ----------

spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.ventas_denegadas_new_mod').columns

# COMMAND ----------

spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.ventas_aceptadas_new_mod').where('CODMES >= 202201').limit(100).display()

# COMMAND ----------

# Aceptadas

df_ace = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.ventas_aceptadas').join(spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.ventas_aceptadas_new_mod').select('CODMES', 'CODCLAVEUNICOCLI', 'PD_4Q23'), on = ['CODMES', 'CODCLAVEUNICOCLI'], how = 'left')
df_ace_def = df_ace.join(df_defs, on = ['CODMES', 'CODCLAVEUNICOCLI'], how = 'left')

start = time.time()
write_to_storage_partitioned(df_ace_def,
                            'hm_af_ventas_aceptadas',
                            'CODMES',
                             npart=20,
                             dropOld = True)
elapsed = time.time() - start
print("Process elapsed : %f minutes" %(elapsed/60))


# COMMAND ----------

# Denegadas

df_den = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.ventas_denegadas').join(spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.ventas_denegadas_new_mod').select('CODMES', 'CODCLAVEUNICOCLI', 'PD_4Q23'), on = ['CODMES', 'CODCLAVEUNICOCLI'], how = 'left')
df_den = df_den.withColumn('CODMES_F2', add_codmes_spark('CODMES', +3))

cosechas_rcc = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_cosechas_rcc_pyme_seg')
cosechas_rcc = cosechas_rcc.join(df_defs, on =['CODMES', 'CODCLAVEUNICOCLI'], how = 'left')
cosechas_rcc = cosechas_rcc.withColumnRenamed('CODMES', 'CODMES_COSECHA')

df_den_cos = df_den.join(cosechas_rcc, on = ['CODCLAVEUNICOCLI'], how = 'left')
df_den_cos = df_den_cos.filter(F.col("CODMES_COSECHA").between(F.col("CODMES"), F.col("CODMES_F2")))
df_den_cos = df_den_cos.filter(F.col("CODEMPSISTEMAFINANCIERODEUDA") != '00001')
df_den_cos = df_den_cos.filter(F.col("MONTO_COSECHA") >= 50_000)

start = time.time()
write_to_storage_partitioned(df_den_cos,
                            'hm_af_ventas_denegadas',
                            'CODMES_COSECHA',
                             npart=20,
                             dropOld = True)
elapsed = time.time() - start
print("Process elapsed : %f minutes" %(elapsed/60))


# COMMAND ----------

df_denegadas = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_af_ventas_denegadas')
df_aceptadas = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_af_ventas_aceptadas').where('CODMES >= 202201')

# COMMAND ----------

df_denegadas = df_denegadas.withColumn("year",  F.col("CODMES_COSECHA").substr(1, 4)) \
                           .withColumn("month", F.col("CODMES_COSECHA").substr(5, 2).cast("int")) \
                           .withColumn("quarter", F.expr("floor((month - 1) / 3) + 1").cast("string")) \
                           .withColumn("year_quarter", F.concat(col("year"), F.lit("Q"), F.col("quarter")))

df_aceptadas = df_aceptadas.withColumn("year",  F.col("CODMES").substr(1, 4)) \
                           .withColumn("month", F.col("CODMES").substr(5, 2).cast("int")) \
                           .withColumn("quarter", F.expr("floor((month - 1) / 3) + 1").cast("string")) \
                           .withColumn("year_quarter", F.concat(col("year"), F.lit("Q"), F.col("quarter")))

# COMMAND ----------

# Crear la columna de año y semestre para df_denegadas
df_denegadas = df_denegadas.withColumn("year", F.col("CODMES_COSECHA").substr(1, 4)) \
                           .withColumn("month", F.col("CODMES_COSECHA").substr(5, 2).cast("int")) \
                           .withColumn("semester", F.expr("floor((month - 1) / 6) + 1").cast("string")) \
                           .withColumn("year_semester", F.concat(col("year"), F.lit("S"), F.col("semester")))

# Crear la columna de año y semestre para df_aceptadas
df_aceptadas = df_aceptadas.withColumn("year", F.col("CODMES").substr(1, 4)) \
                           .withColumn("month", F.col("CODMES").substr(5, 2).cast("int")) \
                           .withColumn("semester", F.expr("floor((month - 1) / 6) + 1").cast("string")) \
                           .withColumn("year_semester", F.concat(col("year"), F.lit("S"), F.col("semester")))

# COMMAND ----------

df_full = df_aceptadas.select('year_quarter','year_semester','CODCLAVEUNICOCLI', 'SOBPRODUCTO','DEF60_RCC_12', 'PD_ORIG', 'PD_4Q23').union(df_denegadas.select('year_quarter','year_semester','CODCLAVEUNICOCLI', 'SOBPRODUCTO','DEF60_RCC_12', 'PD_ORIG', 'PD_4Q23'))


# COMMAND ----------

df_full.groupby("year_quarter").pivot('SOBPRODUCTO').count().sort('year_quarter').display()

# COMMAND ----------

pddf_aceptadas = df_aceptadas.toPandas()
pddf_denegadas = df_denegadas.toPandas()
pddf_full = df_full.toPandas()  


# COMMAND ----------

pddf_aceptadas.isnull().sum()

# COMMAND ----------

from sklearn.metrics import roc_auc_score
def gini(actual, pred):
    try:
      return 2 * roc_auc_score(actual, pred) - 1
    except:
      return None


# COMMAND ----------


#pddf_aceptadas.groupby("year_semester").apply(lambda x: gini(x["DEF60_RCC_12"].fillna(0), x["PD_ORIG"].fillna(0))).reset_index()
pddf_aceptadas.groupby("year_semester").apply(lambda x: gini(x["DEF60_RCC_12"].fillna(0), x["PD_4Q23"].fillna(0))).reset_index()


# COMMAND ----------



# COMMAND ----------

#pddf_full.groupby("year_semester").apply(lambda x: gini(x["DEF60_RCC_12"].fillna(0), x["PD_ORIG"].fillna(0))).reset_index()
pddf_full.groupby("year_quarter").apply(lambda x: gini(x["DEF60_RCC_12"].fillna(0), x["PD_4Q23"].fillna(0))).reset_index()


# COMMAND ----------

#pddf_full[pddf_full.SOBPRODUCTO == 'AFM'].groupby("year_semester").apply(lambda x: gini(x["DEF60_RCC_12"].fillna(0), x["PD_ORIG"].fillna(0))).reset_index()
pddf_full[pddf_full.SOBPRODUCTO == 'AFM'].groupby("year_quarter").apply(lambda x: gini(x["DEF60_RCC_12"].fillna(0), x["PD_4Q23"].fillna(0))).reset_index()




# COMMAND ----------

#pddf_full[pddf_full.SOBPRODUCTO == 'AFI'].groupby("year_semester").apply(lambda x: gini(x["DEF60_RCC_12"].fillna(0), x["PD_ORIG"].fillna(0))).reset_index()
pddf_full[pddf_full.SOBPRODUCTO == 'AFI'].groupby("year_quarter").apply(lambda x: gini(x["DEF60_RCC_12"].fillna(0), x["PD_4Q23"].fillna(0))).reset_index()

# COMMAND ----------

#pddf_full[pddf_full.SOBPRODUCTO == 'MPP'].groupby("year_semester").apply(lambda x: gini(x["DEF60_RCC_12"].fillna(0), x["PD_ORIG"].fillna(0))).reset_index()
pddf_full[pddf_full.SOBPRODUCTO == 'MPP'].groupby("year_quarter").apply(lambda x: gini(x["DEF60_RCC_12"].fillna(0), x["PD_4Q23"].fillna(0))).reset_index()

# COMMAND ----------

df_denegadas = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_af_ventas_denegadas')
df_denegadas.approxQuantile("MONTO_COSECHA", [0.01, 0.5, 0.99], 0.0001)

# COMMAND ----------

df_aceptadas = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_af_ventas_aceptadas')
df_aceptadas.groupby('CODMES').agg(F.count('CODCLAVECUC').alias('N'),
                                           F.mean('DEF60_RCC_12').alias('RD12'),
                                           F.mean('PD_ORIG').alias('PD_ORIG')).sort('CODMES').display()

# COMMAND ----------

spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.ventas_denegadas').groupby('CODMES').agg(F.count('CODCLAVECUC').alias('N')).sort('CODMES').display()

# COMMAND ----------

df_denegadas.groupby('CODMES_COSECHA').agg(F.count('CODCLAVECUC').alias('N'),
                                           F.mean('DEF60_RCC_12').alias('RD12'),
                                           F.mean('PD_ORIG').alias('PD_ORIG')).sort('CODMES_COSECHA').display()

# COMMAND ----------

df_denegadas.where('CODMES_COSECHA <= 202310').groupby('CODEMPSISTEMAFINANCIERODEUDA').agg(F.count('CODCLAVECUC').alias('N'),
                                           F.mean('DEF60_RCC_12').alias('RD12'),
                                           F.mean('PD_ORIG').alias('PD_ORIG')).sort('N', ascending = False).display()
