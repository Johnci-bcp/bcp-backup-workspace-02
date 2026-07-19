# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))

from utils import *
from write_to_storage import *

# COMMAND ----------

df_llaves=spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.mm_relacionadora_cli_py_f")
df_llaves = df_llaves.select('codinternocomputacional', 'codclavecic')
df_llaves.columns

# COMMAND ----------

dfmtzPROD=spark.table("catalog_lhcl_prod_bcp.bcp_edv_mmgr.hm_matrizdeudorrccproducto")
dfmtzPROD = dfmtzPROD.select('CODMES', 'codclaveunicocli','rcc_pct_sfent3_sfent24_rt_u24','rcc_ctd_mes_act_sf_buen_mal_1000_u12',
                             'rcc_ctd_sf_0_nre_mal_max_u3m','rcc_pct_utl_12_tc_rt_u12','rcc_pct_utl3_utl12_v1_rt_u12','rcc_pct_utl3_utl6_tc_v1_rt_u6m') \
                     .withColumn('CODMES_PROD', add_codmes_spark('CODMES', +1)).drop('CODMES')
dfmtzPROD.columns
dfmtzPROD.agg(F.min('CODMES_PROD')).show()
dfmtzPROD.agg(F.max('CODMES_PROD')).show()

# COMMAND ----------

dfmtzCONS=spark.table("catalog_lhcl_prod_bcp.bcp_edv_mmgr.hm_matrizdeudorrccconsumo")
dfmtzCONS.columns
dfmtzCONS = dfmtzCONS.select('CODMES', 'codinternocomputacional','codclaveunicocli','rcc_mto_rdv_con_prm_u9m','rcc_ctd_deu_con_ba_prm_u6m') \
                     .withColumn('CODMES_PROD', add_codmes_spark('CODMES', +1)).drop('CODMES')
dfmtzCONS.agg(F.min('CODMES_PROD')).show()
dfmtzCONS.agg(F.max('CODMES_PROD')).show()
dfmtzCONS.columns

# COMMAND ----------

dfmtzCONC=spark.table("catalog_lhcl_prod_bcp.bcp_edv_mmgr.hm_matrizdeudorrccotroconcepto")
dfmtzCONC.columns
dfmtzCONC.agg(F.min('CODMES')).show()
dfmtzCONC.agg(F.max('CODMES')).show()
dfmtzCONC = dfmtzCONC.select('CODMES', 'codinternocomputacional','codclaveunicocli','rcc_ctd_ent_nbm_prm_u9m','rcc_ctd_gar_frq_u3m') \
                     .withColumn('CODMES_PROD', add_codmes_spark('CODMES', +1)).drop('CODMES')
dfmtzCONC.agg(F.min('CODMES_PROD')).show()
dfmtzCONC.agg(F.max('CODMES_PROD')).show()
dfmtzCONC.columns
