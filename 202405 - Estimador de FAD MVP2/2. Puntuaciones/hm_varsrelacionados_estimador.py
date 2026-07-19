# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_modelogestion_vu.md_clienterbmpyme')

windowSpec = Window.partitionBy("CODCLAVEUNICOCLI").orderBy(df["CODINTERNOCOMPUTACIONAL"].desc())

md_cliente_tmp = df.where((df["tipclasifcli"] != "CD") & (df["tipclasifcli"] != "CF") & (df["FLGREGELIMINADO"] == "N")) \
                   .withColumn("ranking", F.row_number().over(windowSpec)) \
                   .select(F.col("CODCLAVEUNICOCLI"),
                           F.col("CODINTERNOCOMPUTACIONAL"),
                           F.col("TIPCLASIFCLI").alias("TIPCLI"),
                           F.col("flgregeliminado"),
                           F.col("TIPCLASIFINTERNAPARTY").alias("TIPPER"),
                           F.col("ranking"))


# COMMAND ----------

spark.sql('select * from bcp_edv_mmgr.relacionados_input')

# COMMAND ----------

  relacionados = spark.sql('select * from bcp_edv_mmgr.relacionados_input')
  
  relacionados = relacionados.filter((F.col('CODMES') >= CodmesIni) & (F.col('CODMES') <= CodmesFin))
  relacionados = relacionados.select(F.col('CODMES').alias('CODMES').cast('int'),
                                   F.col('CODCLAVECUC').cast('int'),
                                   F.col('CODCLAVECUC_REL').cast('int'),
                                   F.col('PARTICIPACION').cast('double'),
                                   F.col('TIPO_RELACIONADO').cast('string'))
  

# COMMAND ----------

relacionados = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_apppyme_vu.hm_relacionadoapppyme')\
                    .filter(F.col('CODCLAVEUNICOCLI').isNotNull())\
                    .select(F.col('CODMES').cast('int').alias('CODMES'),
                            F.col('CODCLAVEUNICOCLI').cast('string').alias('CODCLAVEUNICOCLI'), 
                            F.col('CODCLAVEUNICOCLIREL').cast('string').alias('CODCLAVEUNICOCLIREL'), 
                            F.col('destiprel').cast('string').alias('TIPO_RELACIONADO'), 
                            F.col('pctparticipacionrel').cast('double').alias('PARTICIPACION'))\
                    .distinct()
