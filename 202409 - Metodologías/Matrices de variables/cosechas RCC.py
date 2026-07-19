# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/jcaballerot@bcp.com.pe/bcp-coemmgr-monitoring/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

df_rcc = spark.table("catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_v.hm_detconceptodeudorrcc")
df_rcc = uppercase_cols(df_rcc)
df_rcc = df_rcc.filter('codmes >= 202212')


# COMMAND ----------



aggRCC = df_rcc.filter(F.col("CODCTACONTABLESBS").substr(1, 2) == '14')\
               .filter(F.col("CODCTACONTABLESBS").substr(7, 2) == '06')\
        .groupBy("CODMES", "CODCLAVEUNICOCLI", "CODEMPSISTEMAFINANCIERODEUDA")\
        .agg(
        F.sum(F.when((F.col("CODCTACONTABLESBS").substr(4, 1) == '1') & 
                     (F.col("CODCTACONTABLESBS").substr(5, 2).isin('02', '13', '12')), F.col("MTODEUDASOL")).otherwise(0)
              ).alias("DEUDA_PYME_VIGENTE"),
        F.sum(F.when((F.col("CODCTACONTABLESBS").substr(4, 1) == '1') & 
                     (F.col("CODCTACONTABLESBS").substr(5, 2) == '03'), F.col("MTODEUDASOL")).otherwise(0)
              ).alias("DEUDA_CONS_VIGENTE"),
        F.sum(F.when((F.col("CODCTACONTABLESBS").substr(7, 2) == '02') &
                     (F.col("CODCTACONTABLESBS").substr(4, 1) == '1') &
                     (F.col("CODCTACONTABLESBS").substr(5, 2).isin('02', '13', '12')), F.col("MTODEUDASOL")).otherwise(0)
              ).alias("DEUDA_PYME_VIG_REV"),
        F.sum(F.when((F.col("CODCTACONTABLESBS").substr(7, 2) != '02') &
                     (F.col("CODCTACONTABLESBS").substr(4, 1) == '1') &
                     (F.col("CODCTACONTABLESBS").substr(5, 2).isin('02', '13', '12')), F.col("MTODEUDASOL")).otherwise(0)
              ).alias("DEUDA_PYME_VIG_NOREV"),
        F.sum(F.when((F.col("CODCTACONTABLESBS").substr(7, 2) == '02') &
                     (F.col("CODCTACONTABLESBS").substr(4, 1) == '1') &
                     (F.col("CODCTACONTABLESBS").substr(5, 2) == '03'), F.col("MTODEUDASOL")).otherwise(0)
              ).alias("DEUDA_CONS_VIG_REV"),
        F.sum(F.when((F.col("CODCTACONTABLESBS").substr(7, 2) != '02') &
                     (F.col("CODCTACONTABLESBS").substr(4, 1) == '1') &
                     (F.col("CODCTACONTABLESBS").substr(5, 2) == '03'), F.col("MTODEUDASOL")).otherwise(0)
              ).alias("DEUDA_CONS_VIG_NOREV"),
        F.sum(F.when(F.col("CODCTACONTABLESBS").substr(4, 1).isin('3', '4', '5', '6'), F.col("MTODEUDASOL")).otherwise(0)
              ).alias("DEUDA_NOVIGENTE")
        )

# COMMAND ----------


# Define IDs and columns to expand
ids = ['CODMES', 'CODCLAVEUNICOCLI']
colsToExpand = list(set(aggRCC.columns) - set(ids + ['CODEMPSISTEMAFINANCIERODEUDA', 'DEUDA_NOVIGENTE']))

# Grouping and aggregation
aggRCC_cli = aggRCC.groupby(ids).agg(*[F.sum(F.col(x)).alias(x + '_CLI') for x in colsToExpand])

##############################################################################

# Filtering and creating CODMES_CRUCE column
df = aggRCC.withColumn('CODMES_CRUCE', add_codmes_spark('CODMES', 0))

ids_cruce = ['CODMES_CRUCE', 'CODCLAVEUNICOCLI', 'CODEMPSISTEMAFINANCIERODEUDA']

############################

# Entities 1 month before
dfbe = aggRCC.withColumn('CODMES_CRUCE', add_codmes_spark('CODMES', 1))
colsToRename = list(set(dfbe.columns) - set(ids_cruce))
dfbe2 = dfbe.select(*[F.col(s).alias(s + '_A1') if s in colsToRename else s for s in dfbe.columns])
df = df.join(dfbe2, on=ids_cruce, how='left_outer')

# Entities 1 month after
dfaf = aggRCC.withColumn('CODMES_CRUCE', add_codmes_spark('CODMES', -1))
dfaf2 = dfaf.select(*[F.col(s).alias(s + '_1') if s in colsToRename else s for s in dfaf.columns])
df = df.join(dfaf2, on=ids_cruce, how='left_outer')

############################

ids_cli = ['CODMES_CRUCE', 'CODCLAVEUNICOCLI']

# Client 1 month before
dfbecli = aggRCC_cli.withColumn('CODMES_CRUCE', add_codmes_spark('CODMES', 1)).drop('CODMES')
colsToRename_cli = list(set(dfbecli.columns) - set(ids_cli))
dfbecli2 = dfbecli.select(*[F.col(s).alias(s + '_A1') if s in colsToRename_cli else s for s in dfbecli.columns])
df = df.join(dfbecli2, on=ids_cli, how='left_outer')

# Client 1 month after
dfafcli = aggRCC_cli.withColumn('CODMES_CRUCE', add_codmes_spark('CODMES', -1)).drop('CODMES')
dfafcli2 = dfafcli.select(*[F.col(s).alias(s + '_1') if s in colsToRename_cli else s for s in dfafcli.columns])
df = df.join(dfafcli2, on=ids_cli, how='left_outer')

# Client same month
dfsame = aggRCC_cli.withColumn('CODMES_CRUCE', add_codmes_spark('CODMES', 0)).drop('CODMES')
dfsame2 = dfsame.select(*[F.col(s).alias(s) if s in colsToRename_cli else s for s in dfsame.columns])
df = df.join(dfsame2, on=ids_cli, how='left_outer')



# COMMAND ----------

##############################################################################

# Fill null values with 0
df2 = df.na.fill(0)

# Calculating amount
cos_pyme_norev  = df2.withColumn('MONTO_COSECHA', F.col('DEUDA_PYME_VIG_NOREV') - F.col('DEUDA_PYME_VIG_NOREV_A1'))
cos_pyme_rev    = df2.withColumn('MONTO_COSECHA', F.col('DEUDA_PYME_VIG_REV') - F.col('DEUDA_PYME_VIG_REV_A1'))
cos_cons_norev  = df2.withColumn('MONTO_COSECHA', F.col('DEUDA_CONS_VIG_NOREV') - F.col('DEUDA_CONS_VIG_NOREV_A1'))
cos_cons_rev    = df2.withColumn('MONTO_COSECHA', F.col('DEUDA_CONS_VIG_REV') - F.col('DEUDA_CONS_VIG_REV_A1'))

# Getting greater than 0
cos_pyme_norev = cos_pyme_norev.filter(F.col('MONTO_COSECHA') > 0).withColumn('TIPO', F.lit('PYME_NOREV'))
cos_cons_norev = cos_cons_norev.filter(F.col('MONTO_COSECHA') > 0).withColumn('TIPO', F.lit('CONS_NOREV'))
cos_cons_rev = cos_cons_rev.filter(F.col('MONTO_COSECHA') > 0).withColumn('TIPO', F.lit('CONS_REV'))
cos_pyme_rev = cos_pyme_rev.filter(F.col('MONTO_COSECHA') > 0).withColumn('TIPO', F.lit('PYME_REV'))

cosechas = (cos_pyme_norev.union(cos_pyme_rev)
                          .union(cos_cons_norev)
                          .union(cos_cons_rev))

# Calculating balance drop from month 0 to month 1
ratios = [((-F.col(x + '_1') + F.col(x)) / F.col(x)).alias('RATIO_CAIDA_' + x.replace('_VIG', '')) 
          for x in ['DEUDA_PYME_VIG_REV', 'DEUDA_PYME_VIG_NOREV', 'DEUDA_CONS_VIG_REV', 'DEUDA_CONS_VIG_NOREV']]

cosechas = cosechas.select(cosechas.columns + ratios)

# Sorting and dropping unnecessary columns
cosechas = cosechas.sort('CODMES', 'CODCLAVEUNICOCLI').drop('CODMES_CRUCE', 'CODMES_A1', 'CODMES_1')

# COMMAND ----------

start = time.time()
write_to_storage_partitioned(cosechas,
                            'hm_cosechas_rcc_seg',
                            'CODMES',
                             npart=20,
                             dropOld = True)
elapsed = time.time() - start
print("Process elapsed : %f minutes" %(elapsed/60))

# COMMAND ----------


ratioCaida = 0.35
cosechaMin = 1000
cosechaMax = 1700000
    
#######################################################################################

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_cosechas_rcc_seg')

df = df.selectExpr("*",
                   "IF ((CODEMPSISTEMAFINANCIERODEUDA='00173' and CODMES=201407) OR (CODEMPSISTEMAFINANCIERODEUDA='00236' and CODMES=201705),1,0) as FLG_MOV_CARTERA")

df = df.where("""CODEMPSISTEMAFINANCIERODEUDA not in ('00052','00113','00145','00191','00215','00220','00249','00316','00353','00355','00368','00369','00382','00389','00390','00398','00481','00485')  and 
                 CODEMPSISTEMAFINANCIERODEUDA not in ('00022','00154','00157','00159','00164','00179','00223','00226','00232','00234','00248','00373') 
                 and FLG_MOV_CARTERA = 0""")
  
df = df.filter(F.col('TIPO') == 'PYME_NOREV')

df = df.filter((F.col('MONTO_COSECHA') >= cosechaMin) & 
               (F.col('MONTO_COSECHA') <= cosechaMax))

cos_pyme_norev = df.filter((F.col('RATIO_CAIDA_DEUDA_PYME_NOREV') <= ratioCaida) &
                           (F.col('DEUDA_PYME_VIGENTE_CLI') - F.col('DEUDA_PYME_VIGENTE_CLI_A1') > 0))

cosechas_final = cos_pyme_norev.select('CODMES', 'CODCLAVEUNICOCLI', 'MONTO_COSECHA', 'TIPO', 'CODEMPSISTEMAFINANCIERODEUDA')

start = time.time()
write_to_storage_partitioned(cosechas_final,
                            'hm_cosechas_rcc_pyme_seg',
                            'CODMES',
                             npart=20,
                             dropOld = True)
elapsed = time.time() - start
print("Process elapsed : %f minutes" %(elapsed/60))



# COMMAND ----------

spark.sql("""select*from catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_cosechas_rcc_pyme_seg""").display()
