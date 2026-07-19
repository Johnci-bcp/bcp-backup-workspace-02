# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))
sys.path.append(os.path.abspath('/Workspace/Users/rodrigoaasencios@bcp.com.pe/PROCESOS_RECURRENTES/'))

from utils import *
from write_to_storage import *
from data_qa import data_quality_assurance

# COMMAND ----------

spark.table('catalog_lhcl_prod_bcp.BCP_DDV_RBMBCAPYM_APPPYME_VU.hm_relacionadoapppyme').display()

# COMMAND ----------

def input_vars_rel_moddem_moduni(CodmesIni, CodmesFin):
  
  md_cliente_tmp = spark.sql("""Select      
                             CODCLAVEUNICOCLI,
                             CODINTERNOCOMPUTACIONAL,
                             TIPCLASIFCLI AS TIPCLI,
                             flgregeliminado,
                             TIPCLASIFINTERNAPARTY as TIPPER,
                             row_number() over(PARTITION BY CODCLAVEUNICOCLI ORDER BY CODINTERNOCOMPUTACIONAL DESC) ranking
                             FROM catalog_lhcl_prod_bcp.BCP_DDV_RBMBCAPYM_MODELOGESTION_VU.md_clienteRBMPYME
                             where tipclasifcli not in ('CD','CF') AND FLGREGELIMINADO ='N'""")
  
  relacionadora = md_cliente_tmp.select('CODCLAVEUNICOCLI','CODINTERNOCOMPUTACIONAL')
  
  relacionados = spark.table('catalog_lhcl_prod_bcp.BCP_DDV_RBMBCAPYM_APPPYME_VU.hm_relacionadoapppyme')\
                    .filter((F.col('CODMES') >= CodmesIni) & (F.col('CODMES') <= CodmesFin))\
                    .select(
                      F.col('CODMES').cast('int'),
                      "CODCLAVEUNICOCLI",
                      F.col("codclaveunicoclirel").alias('CODCLAVEUNICOCLI_REL'),
                      F.col("pctparticipacionrel").cast('double').alias('PARTICIPACION'),
                      F.col("destiprel").cast('string').alias('TIPO_RELACIONADO'),
                      F.col("flgrelduenio").cast("int").alias("FLGRELDUENIO")
                    )

  relacionados  = relacionados.filter(F.col('CODCLAVEUNICOCLI').isNotNull())
  relacionados  = relacionados.select('CODMES','CODCLAVEUNICOCLI', 'CODCLAVEUNICOCLI_REL','TIPO_RELACIONADO', 'FLGRELDUENIO')
  relacionados  = relacionados.join(relacionadora, on ='CODCLAVEUNICOCLI', how = 'left_outer')
  
#########################################################################################

  relacionadora_rl = relacionadora.withColumnRenamed('CODCLAVEUNICOCLI','CODCLAVEUNICOCLI_REL')
  relacionadora_rl = relacionadora_rl.withColumnRenamed('CODINTERNOCOMPUTACIONAL','CODINTERNOCOMPUTACIONAL_REL')

#########################################################################################

  #relacionados = relacionados.where('CODCLAVECUC = 1703')

  univ = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_rbmbcapym_apppyme_vu.hm_scorepreaprobacionapppyme')\
              .filter((F.col('CODMES') >= CodmesIni) & (F.col('CODMES') <= CodmesFin))\
              .select('CODMES','CODCLAVEUNICOCLI')
  
  univ = univ.join(relacionadora, on = ['CODCLAVEUNICOCLI'], how = 'left_outer')
  univ = univ.select('CODMES', 'CODCLAVEUNICOCLI', 'CODINTERNOCOMPUTACIONAL')
  
#########################################################################################
  
  # Identificas a los dueños
  
  dfRelDueno = relacionados.select('CODMES', 'CODCLAVEUNICOCLI', 'CODINTERNOCOMPUTACIONAL','CODCLAVEUNICOCLI_REL', 'TIPO_RELACIONADO').filter(F.col("FLGRELDUENIO") == 1)


  md_cliente = spark.sql("""Select      
                             CODCLAVEUNICOCLI,
                             CODINTERNOCOMPUTACIONAL,
                             TIPCLASIFCLI AS TIPCLI,
                             flgregeliminado,
                             TIPCLASIFINTERNAPARTY as TIPPER,
                             row_number() over(PARTITION BY CODCLAVEUNICOCLI ORDER BY CODINTERNOCOMPUTACIONAL DESC) ranking
                             FROM catalog_lhcl_prod_bcp.BCP_DDV_RBMBCAPYM_MODELOGESTION_VU.md_clienteRBMPYME
                             where tipclasifcli not in ('CD','CF') AND FLGREGELIMINADO ='N'""")
  
  md_cliente = md_cliente.select('CODCLAVEUNICOCLI','TIPPER').distinct()
  
  
  dfClavTpDueno  = dfRelDueno.join(md_cliente, on = ['CODCLAVEUNICOCLI'], how = "left_outer").distinct()
  
  dfClavTpDueno  = dfClavTpDueno.withColumn('FLGTIPPER', F.when((F.col('TIPPER') == 'E') | 
                   (F.col('CODCLAVEUNICOCLI') != F.col('CODCLAVEUNICOCLI_REL')), F.lit('J')).otherwise(F.lit('N')))

  
  dfRelDueno = dfClavTpDueno.withColumn(
                  'CODCLAVEUNICOCLI_REL',
                  F.when(
                    F.col('FLGTIPPER') == 'N',
                    F.col('CODCLAVEUNICOCLI')
                  ).otherwise(F.col('CODCLAVEUNICOCLI_REL'))
                ).groupBy(
                  'CODMES',
                  'CODCLAVEUNICOCLI'
                ).agg(
                  F.max(col('CODCLAVEUNICOCLI_REL')).alias('CODCLAVEUNICOCLI_REL')
                )
  
  univ = univ.join(dfRelDueno, on = ['CODMES','CODCLAVEUNICOCLI'], how = 'left_outer')
  
  univ = univ.join(relacionadora_rl, on = ['CODCLAVEUNICOCLI_REL'], how = 'left_outer')
  
  
  #univ = univ.where('CODCLAVECUC = 1703')
  
##################################################################################################
  
  # MATRIZ TRX
  
  tbl_trx = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_transacciones_evolucion_prod')\
                .filter((F.col('CODMES') >= CodmesIni) & (F.col('CODMES') <= CodmesFin))\
                .select('CODMES','CODINTERNOCOMPUTACIONAL','MTOTOTALTRX_maxPrev6',
                         'MTOTOTALTRXNETO_maxPrev12','MTOTOTALABONOS_NUMABONOS_rat_avg6_avg6',
                         'MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12') 

  tbl_trx_rl = tbl_trx.withColumnRenamed('CODINTERNOCOMPUTACIONAL','CODINTERNOCOMPUTACIONAL_REL')
  tbl_trx_rl = tbl_trx_rl.withColumnRenamed('MTOTOTALTRX_maxPrev6','MTOTOTALTRX_maxPrev6_RL')
  tbl_trx_rl = tbl_trx_rl.withColumnRenamed('MTOTOTALTRXNETO_maxPrev12','MTOTOTALTRXNETO_maxPrev12_RL')
  tbl_trx_rl = tbl_trx_rl.withColumnRenamed('MTOTOTALABONOS_NUMABONOS_rat_avg6_avg6','MTOTOTALABONOS_NUMABONOS_rat_avg6_avg6_RL')
  tbl_trx_rl = tbl_trx_rl.withColumnRenamed('MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12','MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12_RL')

  # MATRIX RS
  
  tbl_rs = spark.table('catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_vu.hm_matrizresumensaldoactivopasivo')
  tbl_rs = tbl_rs.filter((F.col('CODMES') >= CodmesIni) & (F.col('CODMES') <= CodmesFin))
  #tbl_rs.count()
  #tbl_rs.show(10)
  
  tbl_rs = tbl_rs.withColumnRenamed('codinternocomputacional','CODINTERNOCOMPUTACIONAL')

  tbl_rs = tbl_rs.select(['CODMES','CODINTERNOCOMPUTACIONAL']+['PROD_MTO_SLD_PRM_PAS_MED_U24',
                                                 'PROD_MTO_SLD_PRM_PSAV_MAX_U24',
                                                 'PROD_ANT_ACT_TOT_U24'])

  tbl_rs = tbl_rs.withColumnRenamed('PROD_MTO_SLD_PRM_PAS_MED_U24','PMPASIVO_MED_24')
  tbl_rs = tbl_rs.withColumnRenamed('PROD_MTO_SLD_PRM_PSAV_MAX_U24','PMSAV_MAX_24')
  tbl_rs = tbl_rs.withColumnRenamed('PROD_ANT_ACT_TOT_U24','ANTIGUEDAD_ACT_TOT')

  tbl_rs_rl = tbl_rs.withColumnRenamed('CODINTERNOCOMPUTACIONAL','CODINTERNOCOMPUTACIONAL_REL')
  tbl_rs_rl = tbl_rs_rl.withColumnRenamed('PMPASIVO_MED_24','PMPASIVO_MED_24_RL')
  tbl_rs_rl = tbl_rs_rl.withColumnRenamed('PMSAV_MAX_24','PMSAV_MAX_24_RL')
  tbl_rs_rl = tbl_rs_rl.withColumnRenamed('ANTIGUEDAD_ACT_TOT','ANTIGUEDAD_ACT_TOT_RL')
  
    
  df_final = univ.join(tbl_rs, on = ['CODMES','CODINTERNOCOMPUTACIONAL'], how = 'left_outer')
  df_final = df_final.join(tbl_rs_rl, on = ['CODMES','CODINTERNOCOMPUTACIONAL_REL'], how = 'left_outer')
  
  df_final = df_final.select([F.when(F.col(c).isin(\
                         1111111111, -1111111111, 2222222222, -2222222222, 3333333333,
                        -3333333333, 4444444444,5555555555, 6666666666,7777777777, -99,
                        -999,444444.4444,555555.5555, 666666.6666, 77777.7777, 111111.1111,
                        -111111.1111,222222.2222,-222222.2222,333333.3333,-333333.3333), None).otherwise(F.col(c)).alias(c) for c in df_final.columns])

  df_final = df_final.join(tbl_trx, on = ['CODMES','CODINTERNOCOMPUTACIONAL'], how = 'left_outer')
  df_final = df_final.join(tbl_trx_rl, on = ['CODMES','CODINTERNOCOMPUTACIONAL_REL'], how = 'left_outer')
  
  write_to_storage_partitioned(df_final, 
                    tableName = 'hm_varsrelacionados_input_estimador_fad', 
                    partitionField = "CODMES", 
                    dropOld = False,
                    squad="fabrica",
                    location = None)


# input_vars_rel_moddem_moduni(202403,202403)




def calculo_varsrel_moddem_moduni(CodmesIni,CodmesFin):
  
  df_final = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_varsrelacionados_input_estimador_fad')
  df_final = df_final.filter(F.col('CODMES').between(CodmesIni, CodmesFin))

    
  df_final = df_final.withColumn(
							'MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12_AGGSUM',
							F.when(
								col('MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12').isNull() &
								col('MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12_RL').isNull(),
								F.lit(None)
							).otherwise(
								F.when(
									F.col('CODCLAVEUNICOCLI') == F.col('CODCLAVEUNICOCLI_REL'),
									F.col('MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12')
								).otherwise(
                	F.coalesce(col('MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12'), F.lit(0)) +
									F.coalesce(col('MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12_RL'), F.lit(0))
								)
							)
						 )

  
  df_final = df_final.select('CODMES','CODCLAVEUNICOCLI','CODINTERNOCOMPUTACIONAL','MTOTOTALCARGOS_NUMCARGOS_rat_avg12_avg12_AGGSUM')
  
  write_to_storage_partitioned(df_final,
                    tableName = 'hm_varsrelacionados_estimador_fad', 
                    partitionField = "CODMES", 
                    dropOld = True,
                    squad = "fabrica",
                    location = None
                    )


# COMMAND ----------

#input_vars_rel_moddem_moduni(202405, 202405)
calculo_varsrel_moddem_moduni(202405,202405)

# COMMAND ----------

spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_varsrelacionados_estimador_fad").columns

# COMMAND ----------

spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_varsrelacionados_estimador_fad").\
    groupby("CODMES").count().sort("CODMES").display()
