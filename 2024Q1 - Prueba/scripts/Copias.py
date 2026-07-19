# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))

from utils import *
from write_to_storage import *

# COMMAND ----------

df_cloud1 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.development_base_est_alp_2024q1_train")
df_cloud2 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.development_base_est_alp_2024q1_test")
df_cloud3 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.development_base_est_alp_2024q1_oot")


# COMMAND ----------


write_to_storage_partitioned(df_cloud1, tableName = "development_base_est_alp_2024q1_train", partitionField = "codmes", dropOld = True, squad="pilotos")
write_to_storage_partitioned(df_cloud2, tableName = "development_base_est_alp_2024q1_test", partitionField = "codmes", dropOld = True, squad="pilotos")
write_to_storage_partitioned(df_cloud3, tableName = "development_base_est_alp_2024q1_oot", partitionField = "codmes", dropOld = True, squad="pilotos")


# COMMAND ----------

df_cloud4 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.GeoVar_202307_v3")
write_to_storage(df_cloud4, tableName = "GeoVar_202307_v3", squad="pilotos")

