# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/jcaballerot@bcp.com.pe/bcp-coemmgr-monitoring/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_appcampaniapyme_vu.hd_clienteinhibicioncampaniarbmpyme').filter(F.col('desmotivoinhibicion') == 'FRAUDE')
df.select('fecdia').distinct().sort('fecdia').display()

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from
# MAGIC
# MAGIC where desmotivoinhibicion='FRAUDE'
# MAGIC and fecdia=(select max(fecdia) from catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_appcampaniapyme_vu.hd_clienteinhibicioncampaniarbmpyme)
# MAGIC  

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.BCP_DDV_ADRMMGR_SEGINFOBCAPER.HM_CONCEPTOCOSECHARCCTCRBMMMGR')


# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.BCP_DDV_ADRMMGR_SEGINFOBASESGENERALES.TER_MD_EMPRESAMIC')


# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_solicitudes_bcp_wkc_scores_vf_es')
df.display()

# COMMAND ----------


df = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_appcampaniapyme_v.hm_scorecampaniacen')


# COMMAND ----------

df.display()

# COMMAND ----------

!pip3 install shap

# COMMAND ----------

import numpy as np
np.__version__

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_rcc_harvest_monitoring')
df = df.filter(df.CODMES == '202412')


# COMMAND ----------

df.groupby('CODEMPSISTEMAFINANCIERODEUDA').agg(F.count(F.col('MONTO_COSECHA_PYME_NOREV')).alias('N'),
                                               F.sum(F.col('MONTO_COSECHA_PYME_NOREV')).alias('MONTO')
                                               ).sort('N', ascending=False).toPandas()
