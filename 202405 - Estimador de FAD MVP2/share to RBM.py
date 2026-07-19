# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_202405_estimador_mvp2")

write_to_storage_partitioned(
    df,
    tableName = "universo_202405_estimador_mvp2",
    partitionField = "codloteoferta",
    dropOld = True,
    squad="pilotos", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)
    


# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_202405_estimador_mvp2_representatividad")

write_to_storage_partitioned(
    df,
    tableName = "universo_202405_estimador_mvp2_representatividad",
    partitionField = "codloteoferta",
    dropOld = True,
    squad="pilotos", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)

# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.HM_FLUJOS_fad_mvp2_f")

write_to_storage_partitioned(
    df,
    tableName = "HM_FLUJOS_fad_mvp2_f",
    partitionField = "CODMES_PROD",
    dropOld = True,
    squad="pilotos", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)

# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.HM_FLUJOS_fad_mvp2_f")
df.columns
