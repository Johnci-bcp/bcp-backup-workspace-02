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

df = read_hive_table("bcp_edv_mesapymesh.hm_universe_alpha_campaign_202404_202405_top_rcc_pas_rbm", **creds)

write_to_storage_partitioned(
    df,
    tableName = "hm_universe_alpha_campaign_202404_202405_top_rcc_pas_rbm",
    partitionField = "CODMES_PROD",
    dropOld = True,
    squad="pilotos", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)



# COMMAND ----------

df_cloud = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_universe_alpha_campaign_202404_202405_top_rcc_pas_rbm")
df_cloud.display(10)

# COMMAND ----------

pddf = pd.read_csv('/Workspace/Users/jcaballerot@bcp.com.pe/2024Q1 - Prueba/scripts/HM_FLUJOS_fad_mvp1.csv')
df = spark.createDataFrame(pddf)

write_to_storage_partitioned(
    df,
    tableName = "HM_FLUJOS_fad_mvp1",
    partitionField = "CODMES_FLUJO",
    dropOld = True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)

df_cloud = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.HM_FLUJOS_fad_mvp1")
df_cloud.display(10)

# COMMAND ----------

df = read_hive_table("bcp_edv_mesapymesh.keys_segmented_alpha_from_harvest_univ", **creds)
df.display(10)

# COMMAND ----------

# MAGIC %md
# MAGIC #### Escritura de tabla

# COMMAND ----------

write_to_storage_partitioned(
    df,
    tableName = f"keys_segmented_alpha_from_harvest_univ",
    partitionField = "codmes_prod",
    dropOld = True,
    squad="pilotos", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)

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

df_cloud = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.keys_segmented_alpha_from_harvest_univ")
df_cloud.display(10)

# COMMAND ----------

# MAGIC %md
# MAGIC
