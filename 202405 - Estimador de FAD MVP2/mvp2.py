# Databricks notebook source
# MAGIC %md
# MAGIC ### Migración de tablas temporales a cloud

# COMMAND ----------

# MAGIC %md
# MAGIC #### Importación de librerías

# COMMAND ----------

import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

# MAGIC %md
# MAGIC #### Ejecutar para la lectura desde Lake On-Premise

# COMMAND ----------

# MAGIC %run "/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/impala_dialect"

# COMMAND ----------

# MAGIC %md
# MAGIC #### Credenciales para la lectura desde On-Premise

# COMMAND ----------

creds = set_credentials("S46761")

# COMMAND ----------

# MAGIC %md
# MAGIC #### Lectura de tablas de Lake On-Premise

# COMMAND ----------

df_cloud = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.HM_FLUJOS_features_bm")
df_cloud.display(10)

# COMMAND ----------

sunat = spark.table("catalog_lhcl_prod_bcp.bcp_udv_ext_vu.H_PARTYEMPLEADOSUNAT").select('codclaveunicocli', 'ctdempleado')
# sunat.display(10)


# COMMAND ----------

df_cloud = spark.table("catalog_lhcl_prod_bcp.bcp_edv_mmgr.hm_matrizdeudorrccotradeuda")

# COMMAND ----------

df_cloud = spark.table("catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_v.hm_matrizexperienciacliente")




# COMMAND ----------

df_cloud = spark.table("catalog_lhcl_prod_bcp.bcp_edv_valid_001_v.HM_MTZ_CUOTA_MERCADO")

# COMMAND ----------

df = read_hive_table("bcp_edv_mesapymesh.HM_FLUJOS_copy", **creds)
df.display(10)

# COMMAND ----------

# MAGIC %md
# MAGIC #### Escritura de tabla

# COMMAND ----------

write_to_storage_partitioned(
    df,
    tableName=f"development_base_tuned_est_fad_newoot_1234_pre_riesgos_rep_log_sobre_real",
    partitionField="codmes",
    dropOld=True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location=None,
    npart=20)

# COMMAND ----------

df_cloud = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.development_base_tuned_est_fad_newoot_1234_pre_riesgos_rep_log_sobre_real")
df_cloud.display(10)

# COMMAND ----------

# MAGIC %md
# MAGIC
