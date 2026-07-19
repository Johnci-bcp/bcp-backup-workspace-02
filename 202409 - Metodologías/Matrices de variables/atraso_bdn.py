# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/jcaballerot@bcp.com.pe/bcp-coemmgr-monitoring/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_v.hm_detconceptodeudorrcc")

# COMMAND ----------

base = spark.sql("""
SELECT
  codmes,
  codclaveunicocli,

  MAX(CASE 
        WHEN substr(codctacontablesbs, 4, 1) IN ('1', '3', '5') 
             AND substr(codctacontablesbs, 1, 2) = '14'
             AND codempsistemafinancierodeuda = '00001'
        THEN tipcondiciondiamorosidad 
        ELSE 0 
      END) AS MAXATRASO_RCC_BCP,

  MAX(CASE 
        WHEN substr(codctacontablesbs, 4, 1) IN ('1', '3', '5') 
             AND substr(codctacontablesbs, 1, 2) = '14'
        THEN tipcondiciondiamorosidad 
        ELSE 0 
      END) AS MAXATRASO_RCC /*si se trata de capitales vigentes, reestructurados y vencidos para [Microempresas, meduianas y pequeñas]*/

  /*Eliminar--------------------------------------*/
  , CASE
    WHEN mtodeudasol > 300000 THEN 'MEDIANAS'
    WHEN mtodeudasol > 20000 THEN 'PEQUEÑAS'
    ELSE 'MICROEMPRESAS'
  END AS TIPO_CREDITO

FROM 
  catalog_lhcl_prod_bcp.bcp_ddv_matrizvariables_v.hm_detconceptodeudorrcc
WHERE
  codmes >= 202308 
  AND SUBSTR(codctacontablesbs, 7, 2) <> '04' /*Sacar sobregiros en cta cte*/
  AND SUBSTR(codctacontablesbs, 9, 2) <> '04' /*Sacar prestamos norev otorgados por convenios elegibles*/
  AND (
    (SUBSTR(codctacontablesbs, 1, 2) = '14' 
     AND SUBSTR(codctacontablesbs, 4, 1) IN ('1', '3', '4', '5', '6') 
     AND mtodeudasol > 0) /*Si es capital*/
    OR
    (SUBSTR(codctacontablesbs, 1, 2) = '81' 
      AND SUBSTR(codctacontablesbs, 4, 1) = '3' 
      AND mtodeudasol >0) /*Si son intereses reestructurados*/
    OR
    (CASE WHEN SUBSTR(codctacontablesbs, 1, 2) = '72' 
            AND SUBSTR(codctacontablesbs, 4, 1) = '5' 
            AND SUBSTR(codctacontablesbs, 5, 2) = '06' 
        THEN mtodeudasol END) > 0 /*Si son lineas no usadas*/
  )

GROUP BY
  codmes, 
  codclaveunicocli,
  TIPO_CREDITO /*ELIMINAR---------------------------------*/

ORDER BY codmes ASC;
""")


# COMMAND ----------

# MAGIC %%time
# MAGIC write_to_storage_partitioned(base, 'hm_atraso_analisisbdn_temp',
# MAGIC                                     'codmes',
# MAGIC                                     npart=20,
# MAGIC                                     dropOld=True,
# MAGIC                                     squad='monitoring')

# COMMAND ----------


df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_atraso_analisisbdn_temp")
df = df.sort('codmes', 'codclaveunicocli')
df = df.na.fill(0)
 
colsToExpand = ['MAXATRASO_RCC_BCP', 'MAXATRASO_RCC']
  
aggsIter1 = itertools.product(colsToExpand,
                              [F.max],
                              [1],
                              [3, 6, 12])

aggsIter = itertools.chain(aggsIter1)

dfDefExp = window_aggregate(df,
                            partitionCols = 'codclaveunicocli',
                            orderCol = 'codmes',
                            aggregations = aggsIter)

dfDefExp = dfDefExp.na.fill(0)
#######################################################################################

# COMMAND ----------

# MAGIC %%time
# MAGIC write_to_storage_partitioned(dfDefExp, 'hm_atraso_analisisbdn_agg_temp',
# MAGIC                                        'codmes',
# MAGIC                                        npart=20,
# MAGIC                                        dropOld=True,
# MAGIC                                        squad='monitoring')

# COMMAND ----------

data = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_atraso_analisisbdn_agg_temp")
data = data.fillna(0)
data.limit(10).display()

# COMMAND ----------

#Eliminar simulacion:
simula = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_atraso_analisisbdn_temp")
simula = simula.select('codclaveunicocli', 'codmes', 'TIPO_CREDITO')
# Realizar el join
data = data.join(simula, on=['codclaveunicocli', 'codmes'], how='left')
data.limit(10).display()

# COMMAND ----------

#Formula de Clasificador:

# def tipo_cred_ant(deuda):
#     return when(deuda > 300000, "MEDIANAS")\
#     .when(deuda > 20000, "PEQUEÑA")\
#     .otherwise("MICROEMPRESA")

def clasificacion_crediticia_ant(max_atraso):
    return when(max_atraso > 120, "PERDIDA")\
    .when(max_atraso > 60, "DUDOSO")\
    .when(max_atraso > 30, "DEFICIENTE")\
    .when(max_atraso > 8, "CPP")\
    .otherwise("NORMAL")
        
def clasificacion_crediticia(max_atraso, tipo):
    return when(~tipo.isin('MEDIANAS', 'PEQUEÑAS', 'MICROEMPRESAS'), "-")\
    .when((max_atraso > 120)&(tipo.isin('PEQUEÑAS', 'MICROEMPRESAS')), "PERDIDA")\
    .when((max_atraso > 365)&(tipo.isin('MEDIANAS')), "PERDIDA")\
    .when((max_atraso > 60)&(tipo.isin('PEQUEÑAS', 'MICROEMPRESAS')), "DUDOSO")\
    .when((max_atraso > 120)&(tipo.isin('MEDIANAS')), "DUDOSO")\
    .when((max_atraso > 30)&(tipo.isin('PEQUEÑAS', 'MICROEMPRESAS')), "DEFICIENTE")\
    .when((max_atraso > 60)&(tipo.isin('MEDIANAS')), "DEFICIENTE")\
    .when((max_atraso > 8)&(tipo.isin('PEQUEÑAS', 'MICROEMPRESAS')), "CPP")\
    .when((max_atraso > 1)&(tipo.isin('MEDIANAS')), "CPP")\
    .otherwise("NORMAL")
        
# Aplicamos:

df_rcc = data.withColumn("CLAS_SBS_ANT", clasificacion_crediticia_ant(data["MAXATRASO_RCC"]))
df_rcc = data.withColumn("CLAS_SBS", clasificacion_crediticia(data["MAXATRASO_RCC"], data["TIPO_CREDITO"]))

# COMMAND ----------

df_rcc.limit(10).display()

# COMMAND ----------

#Ejecutar al final, no me da permiso de sobreescribir en agg 
write_to_storage_partitioned(df_rcc, 'hm_atraso_analisisbdn_agg_last_temp',
                                       'codmes',
                                       npart=20,
                                       dropOld=True,
                                       squad='monitoring')
