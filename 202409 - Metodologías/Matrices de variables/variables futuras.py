# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/jcaballerot@bcp.com.pe/bcp-coemmgr-monitoring/'))
from utils import *
from write_to_storage import *


# COMMAND ----------

dfAgg = (spark.sql("""
          SELECT 
            CODMES, CODCLAVEUNICOCLI, 
          
            SUM(CASE WHEN substr(CODCTACONTABLESBS,4,1) in ('1') AND substr(CODCTACONTABLESBS,5,2) in ('02','13','12')  THEN MTODEUDASOL ELSE 0 END) AS DEUDA_PYME_VIGENTE,
            SUM(CASE WHEN substr(CODCTACONTABLESBS,4,1) in ('1') AND substr(CODCTACONTABLESBS,5,2) in ('03') THEN MTODEUDASOL ELSE 0 END) AS DEUDA_CONS_VIGENTE,
            SUM(CASE WHEN substr(CODCTACONTABLESBS,4,1) in ('1') AND substr(CODCTACONTABLESBS,5,2) in ('02', '03', '13','12')  THEN MTODEUDASOL ELSE 0 END) AS DEUDA_PYMECONS_VIGENTE,
            SUM(CASE WHEN substr(CODCTACONTABLESBS,4,1) in ('1','3','4','5','6') AND substr(CODCTACONTABLESBS,5,2) in ('02', '03', '13','12')  THEN MTODEUDASOL ELSE 0 END) AS DEUDA_PYMECONS_TOTAL,
            
            SUM(CASE WHEN substr(CODCTACONTABLESBS,4,1) in ('1') THEN MTODEUDASOL ELSE 0 END) AS DEUDA_VIGENTE,
            SUM(CASE WHEN substr(CODCTACONTABLESBS,4,1) in ('1') AND substr(CODCTACONTABLESBS,5,2) not in ('04') THEN MTODEUDASOL ELSE 0 END) AS DEUDA_VIGENTE_S_HIP,
            
            SUM(CASE WHEN substr(CODCTACONTABLESBS,4,1) in ('3','4','5','6') THEN MTODEUDASOL ELSE 0 END) AS DEUDA_NOVIGENTE,
            
            SUM(CASE WHEN substr(CODCTACONTABLESBS,4,1) in ('1') AND CODEMPSISTEMAFINANCIERODEUDA in ('00001') THEN MTODEUDASOL ELSE 0 END) AS DEUDA_VIGENTE_BCP,
            SUM(CASE WHEN substr(CODCTACONTABLESBS,4,1) in ('1') AND CODEMPSISTEMAFINANCIERODEUDA in ('00001') AND substr(CODCTACONTABLESBS,5,2) in ('02','13','12') THEN MTODEUDASOL ELSE 0 END) AS DEUDA_PYME_VIGENTE_BCP
            

          FROM catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_v.hm_detconceptodeudorrcc
          WHERE 
            substr(CODCTACONTABLESBS,1,2) = '14'
          GROUP BY
            CODMES, CODCLAVEUNICOCLI""").
         withColumn('CODMES',      F.col('CODMES').cast('int')))


# COMMAND ----------

dfAgg = dfAgg.sort('CODMES', 'CODCLAVEUNICOCLI')

mat = [100, 1000, 10000]
cols = ['DEUDA_VIGENTE', 'DEUDA_PYME_VIGENTE', 'DEUDA_VIGENTE_BCP', 'DEUDA_VIGENTE_S_HIP', 'DEUDA_PYMECONS_VIGENTE', 'DEUDA_PYMECONS_TOTAL']

agg = []
for col in cols:
  agg += [F.when(F.col(col) >= x, 
                F.col(col)).otherwise(None).alias(col + '_' + str(x)) for x in mat]


dfAgg2 = dfAgg.select(dfAgg.columns + agg)


# COMMAND ----------


dfAgg2 = dfAgg2.filter(F.col("CODMES") >= 202012)

write_to_storage_partitioned(dfAgg2,
                            'hm_deudasRCC_agg_temp',
                            'CODMES',
                             npart=20,
                             dropOld=True)


# COMMAND ----------


dfAgg2 = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_deudasRCC_agg_temp')

####################################################################################################

start = time.time()
colsToExpand =  [x for x in dfAgg.columns  if x not in ['CODCLAVEUNICOCLI', 'CODMES']]
colsToExpand2 = [x for x in dfAgg2.columns if x not in ['CODCLAVEUNICOCLI', 'CODMES']]  
    
  

# COMMAND ----------



aggsIter1 = itertools.product(colsToExpand2,
                              [F.count],
                              [-2, -5, -11],
                              [0])
  
aggsIter2 = itertools.product(colsToExpand,
                              [F.mean],
                              [-2, -5, -11],
                              [0])
  
aggsIter3 = itertools.product(colsToExpand,
                              [F.mean],
                              [2],
                              [4, 7, 13])


aggsIter = itertools.chain(aggsIter1, aggsIter2, aggsIter3)

dfFinal = window_aggregate(dfAgg2,
                           partitionCols = 'CODCLAVEUNICOCLI',
                           orderCol = 'CODMES',
                           aggregations = aggsIter)
    
dfFinal = dfFinal.sort('CODMES', 'CODCLAVEUNICOCLI')
dfFinal = dfFinal.filter(F.col("CODMES") >= 202201)

write_to_storage_partitioned(dfFinal,
                            'hm_deudas_rcc_pymecons',
                            'CODMES',
                             npart=20,
                             dropOld=True)

elapsed = time.time() - start
print("Process elapsed : %f minutes" %(elapsed/60))



# COMMAND ----------

spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_deudas_rcc_pymecons').columns

# COMMAND ----------

spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_deudas_rcc_pymecons').groupby('CODMES').agg(F.count(F.col('CODCLAVEUNICOCLI'))).sort(by='CODMES', ascending=False).show()
