# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/jcaballerot@bcp.com.pe/bcp-coemmgr-monitoring/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_modelogestion_vu.hm_portafoliocreditopyme')\
               .filter(F.col('ctdmesmaduracion') == 0)

# COMMAND ----------

df_univ = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_modelogestion_vu.hm_clienteuniversopyme')

# COMMAND ----------


