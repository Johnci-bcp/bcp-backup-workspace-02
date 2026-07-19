# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

rcc = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_rcc_deudas_prod')
rcc2 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_rcc_evoluciondeudas_prod')
act  = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_activos_experiencia_prod')
pas = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_pasivos_saldos_prod')
pas2 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_pasivos_evolucionsaldos_prod')
trx = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_transacciones_evolucion_prod')



# COMMAND ----------

pas2.groupby('CODMES').count().sort('CODMES').toPandas().tail()

# COMMAND ----------

# tablon de deudas RCC

rcc = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_rcc_deudas_prod')

rcc = rcc.select(['CODCLAVEUNICOCLI',
        
        'DEUDA_VIGENTE_100_countPrev3',
        'DEUDA_VIGENTE_100_countPrev6',
        'DEUDA_VIGENTE_100_countPrev12',
        'DEUDA_VIGENTE_100_countPrev24',
        'DEUDA_VIGENTE_100_countPrev48',
        
        'DEUDA_VIGENTE_1000_countPrev3',
        'DEUDA_VIGENTE_1000_countPrev6',
        'DEUDA_VIGENTE_1000_countPrev12',
        'DEUDA_VIGENTE_1000_countPrev24',
        'DEUDA_VIGENTE_1000_countPrev48',

        'DEUDA_PYME_VIGENTE_100_countPrev3',
        'DEUDA_PYME_VIGENTE_100_countPrev6',
        'DEUDA_PYME_VIGENTE_100_countPrev12',
        'DEUDA_PYME_VIGENTE_100_countPrev24',
        'DEUDA_PYME_VIGENTE_100_countPrev48',

        'DEUDA_PYME_VIGENTE_1000_countPrev3',
        'DEUDA_PYME_VIGENTE_1000_countPrev6',
        'DEUDA_PYME_VIGENTE_1000_countPrev12',
        'DEUDA_PYME_VIGENTE_1000_countPrev24',
        'DEUDA_PYME_VIGENTE_1000_countPrev48',

        'DEUDA_PYME_VIGENTE_meanPrev3',
        'DEUDA_PYME_VIGENTE_meanPrev6',
        'DEUDA_PYME_VIGENTE_meanPrev12',
        'DEUDA_PYME_VIGENTE_meanPrev24',
        'DEUDA_PYME_VIGENTE_meanPrev48',

        'DEUDA_VIGENTE_meanPrev3',
        'DEUDA_VIGENTE_meanPrev6',
        'DEUDA_VIGENTE_meanPrev12',
        'DEUDA_VIGENTE_meanPrev24',
        'DEUDA_VIGENTE_meanPrev48',

        'DEUDA_VIGENTE_S_HIP_meanPrev3',
        'DEUDA_VIGENTE_S_HIP_meanPrev6',
        'DEUDA_VIGENTE_S_HIP_meanPrev12',
        'DEUDA_VIGENTE_S_HIP_meanPrev24',
        'DEUDA_VIGENTE_S_HIP_meanPrev48',

        'DEUDA_PYME_VIGENTE_rat_avg3_avg6',
        'DEUDA_PYME_VIGENTE_rat_avg6_avg12',
        'DEUDA_PYME_VIGENTE_rat_avg12_avg24',

        'DEUDA_CONS_VIGENTE_rat_avg3_avg6',
        'DEUDA_CONS_VIGENTE_rat_avg6_avg12',
        'DEUDA_CONS_VIGENTE_rat_avg12_avg24',

        'DEUDA_VIGENTE_rat_avg3_avg6',
        'DEUDA_VIGENTE_rat_avg6_avg12',
        'DEUDA_VIGENTE_rat_avg12_avg24',

        'DEUDA_VIGENTE_S_HIP_rat_avg3_avg6',
        'DEUDA_VIGENTE_S_HIP_rat_avg6_avg12',
        'DEUDA_VIGENTE_S_HIP_rat_avg12_avg24',

        'rat_DEUDA_PYME_VIGENTE_meanPrev12_DEUDA_VIGENTE_meanPrev12',
        'rat_DEUDA_VIGENTE_BCP_meanPrev12_DEUDA_VIGENTE_meanPrev12',
        'rat_DEUDA_NOVIGENTE_meanPrev12_DEUDA_VIGENTE_meanPrev12',
        'rat_DEUDA_PYME_VIGENTE_meanPrev12_DEUDA_VIGENTE_S_HIP_meanPrev12',
        'rat_DEUDA_PYME_VIGENTE_BCP_meanPrev12_DEUDA_VIGENTE_S_HIP_meanPrev12',
        'rat_DEUDA_PYME_VIGENTE_BCP_meanPrev12_DEUDA_PYME_VIGENTE_meanPrev12',
        'CODMES'])


# COMMAND ----------

# Tablon de pasivos

pas = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_pasivos_saldos_prod')
pas = pas.select(['codinternocomputacional',
 'MTOSALDOPROMEDIOVIGSOL_100_countPrev3',
 'MTOSALDOPROMEDIOVIGSOL_100_countPrev6',
 'MTOSALDOPROMEDIOVIGSOL_100_countPrev12',
 'MTOSALDOPROMEDIOVIGSOL_100_countPrev24',
 'MTOSALDOPROMEDIOVIGSOL_1000_countPrev3',
 'MTOSALDOPROMEDIOVIGSOL_1000_countPrev6',
 'MTOSALDOPROMEDIOVIGSOL_1000_countPrev12',
 'MTOSALDOPROMEDIOVIGSOL_1000_countPrev24',
 'MTOSALDOPROMEDIOVIGSOL_meanPrev3',
 'MTOSALDOPROMEDIOVIGSOL_meanPrev6',
 'MTOSALDOPROMEDIOVIGSOL_meanPrev12',
 'MTOSALDOPROMEDIOVIGSOL_meanPrev24',
 'MTOSALDOPROMEDIOVIGSOL_rat_avg3_avg6',
 'MTOSALDOPROMEDIOVIGSOL_rat_avg6_avg12',
 'MTOSALDOPROMEDIOVIGSOL_rat_avg12_avg24',
 'codmes'])

# COMMAND ----------

# tablon de transacciones

trx = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_transacciones_evolucion_prod')
trx = trx.select(['CODINTERNOCOMPUTACIONAL',
 'MTOTOTALABONOS_100_countPrev3',
 'MTOTOTALABONOS_100_countPrev6',
 'MTOTOTALABONOS_100_countPrev12',

 'MTOTOTALABONOS_1000_countPrev3',
 'MTOTOTALABONOS_1000_countPrev6',
 'MTOTOTALABONOS_1000_countPrev12',

 'MTOTOTALTRX_meanPrev3',
 'MTOTOTALTRX_meanPrev6',
 'MTOTOTALTRX_meanPrev12',

 'MTOTOTALTRXNETO_meanPrev3',
 'MTOTOTALTRXNETO_meanPrev6',
 'MTOTOTALTRXNETO_meanPrev12',

 'MTOTOTALABONOS_meanPrev3',
 'MTOTOTALABONOS_meanPrev6',
 'MTOTOTALABONOS_meanPrev12',

 'NTRX_meanPrev3',
 'NTRX_meanPrev6',
 'NTRX_meanPrev12',

 'NUMABONOS_meanPrev3',
 'NUMABONOS_meanPrev6',
 'NUMABONOS_meanPrev12',

 'MTOTOTALTRX_rat_avg3_avg6',
 'MTOTOTALTRX_rat_avg6_avg12',
 'MTOTOTALTRXNETO_rat_avg3_avg6',
 'MTOTOTALTRXNETO_rat_avg6_avg12',
 'MTOTOTALABONOS_rat_avg3_avg6',
 'MTOTOTALABONOS_rat_avg6_avg12',

 'NTRX_rat_avg3_avg6',
 'NTRX_rat_avg6_avg12',

 'NUMABONOS_rat_avg3_avg6',
 'NUMABONOS_rat_avg6_avg12',

 'MTOTOTALABONOS_MTOTOTALTRXNETO_rat_avg3_avg3',
 'MTOTOTALABONOS_MTOTOTALTRXNETO_rat_avg6_avg6',
 'MTOTOTALABONOS_MTOTOTALTRXNETO_rat_avg12_avg12',

 'MTOTOTALABONOS_MTOTOTALTRX_rat_avg3_avg3',
 'MTOTOTALABONOS_MTOTOTALTRX_rat_avg6_avg6',
 'MTOTOTALABONOS_MTOTOTALTRX_rat_avg12_avg12',

 'MTOTOTALABONOS_NUMABONOS_rat_avg3_avg3',
 'MTOTOTALABONOS_NUMABONOS_rat_avg6_avg6',
 'MTOTOTALABONOS_NUMABONOS_rat_avg12_avg12',

 'NUMABONOS_NUMCARGOS_rat_avg3_avg3',
 'NUMABONOS_NUMCARGOS_rat_avg6_avg6',
 'NUMABONOS_NUMCARGOS_rat_avg12_avg12',

 'NUMABONOS_NTRX_rat_avg3_avg3',
 'NUMABONOS_NTRX_rat_avg6_avg6',
 'NUMABONOS_NTRX_rat_avg12_avg12',

 'CODMES'])
