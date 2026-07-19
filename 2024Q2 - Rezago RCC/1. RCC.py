# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

rcc = spark.table("catalog_lhcl_prod_bcp.BCP_UDV_INT_vu.H_DEUDORSBSDETALLE")
rcc = rcc.select(rcc.columns + [F.date_format(col("fecdia"), 'yyyyMM').alias("CODMES")])
rcc.createOrReplaceTempView("H_DEUDORSBSDETALLE")


# COMMAND ----------

rcc.groupBy('CODMES').count().sort('CODMES').toPandas()

# COMMAND ----------

dfAgg = (spark.sql("""
          SELECT 
            CODMES, CODCLAVEPARTYDEUDORSBS, 
          
            SUM(CASE WHEN substr(CODCTACONTABLESBS,4,1) in ('1') AND substr(CODCTACONTABLESBS,5,2) in ('02','13','12')  THEN MTODEUDASOL ELSE 0 END) AS DEUDA_PYME_VIGENTE,
            SUM(CASE WHEN substr(CODCTACONTABLESBS,4,1) in ('1') AND substr(CODCTACONTABLESBS,5,2) in ('03') THEN MTODEUDASOL ELSE 0 END) AS DEUDA_CONS_VIGENTE,
            
            SUM(CASE WHEN substr(CODCTACONTABLESBS,4,1) in ('1') THEN MTODEUDASOL ELSE 0 END) AS DEUDA_VIGENTE,
            SUM(CASE WHEN substr(CODCTACONTABLESBS,4,1) in ('1') AND substr(CODCTACONTABLESBS,5,2) not in ('04') THEN MTODEUDASOL ELSE 0 END) AS DEUDA_VIGENTE_S_HIP,
            
            SUM(CASE WHEN substr(CODCTACONTABLESBS,4,1) in ('3','4','5','6') THEN MTODEUDASOL ELSE 0 END) AS DEUDA_NOVIGENTE,
            
            SUM(CASE WHEN substr(CODCTACONTABLESBS,4,1) in ('1') AND CODEMPSISTEMAFINANCIERO in ('00001') THEN MTODEUDASOL ELSE 0 END) AS DEUDA_VIGENTE_BCP,
            SUM(CASE WHEN substr(CODCTACONTABLESBS,4,1) in ('1') AND CODEMPSISTEMAFINANCIERO in ('00001') AND substr(CODCTACONTABLESBS,5,2) in ('02','13','12') THEN MTODEUDASOL ELSE 0 END) AS DEUDA_PYME_VIGENTE_BCP
            

          FROM H_DEUDORSBSDETALLE
          WHERE 
            substr(CODCTACONTABLESBS,1,2) = '14'
          GROUP BY
            CODMES, CODCLAVEPARTYDEUDORSBS""").
         withColumn('CODMES',      F.col('CODMES').cast('int')))


# COMMAND ----------

dfAgg.display(10)
