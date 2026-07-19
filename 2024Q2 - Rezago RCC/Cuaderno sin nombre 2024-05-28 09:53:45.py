# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))

from utils import *
from write_to_storage import *

# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_rcc_evoluciondeudas_prod")
df.groupby('CODMES').count().sort('CODMES').toPandas().tail(10)


# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_rcc_entidades_prod")
df.groupby('CODMES').count().sort('CODMES').toPandas().tail(10)

# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_rcc_deudas_prod_temp")
df.groupby('CODMES').count().sort('CODMES').toPandas().tail(10)

# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_moraponderada")
df.groupby('CODMES').count().sort('CODMES').toPandas().tail(10)


# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_cuota_presunta")
df.groupby('CODMES').count().sort('CODMES').toPandas().tail(10)

