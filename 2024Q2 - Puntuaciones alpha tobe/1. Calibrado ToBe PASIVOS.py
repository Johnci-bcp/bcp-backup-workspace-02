# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

def capping_var(x, sup, inf):
  if x >= sup:
    return sup
  elif x <= inf:
    return inf
  else:
    return x  

def logaritmic(x, a, b): # Logaritmic A With Offset 
    return  a*np.log(x) + b

def cuadratic(x, a, b): # Cuatradic A With Offset 
    return  a*x*x + b 

def linear(x, a, b): # linear A With Offset 
    return  a * (x) + b

from math import *

# COMMAND ----------

def control_calidad_spark(df, llave_temporal, features=None):
    # Si no se especifican características, usar todas las columnas del DataFrame (excepto la llave temporal)
    if features is None:
        features = [col for col in df.columns if col != llave_temporal]
 
    # Crear una lista vacía para almacenar los resultados
    resultados = []
 
    # Para cada columna en la lista de características
    for columna in features:
        # Calcular la media, máximo, mínimo y porcentaje de missings
        media = df.groupby(llave_temporal).agg(F.mean(columna).alias('media'))
        maximo = df.groupby(llave_temporal).agg(F.max(columna).alias('maximo'))
        minimo = df.groupby(llave_temporal).agg(F.min(columna).alias('minimo'))
        missings = df.withColumn('is_null', F.when(F.col(columna).isNull(), 1).otherwise(0)).groupby(llave_temporal).agg(F.mean('is_null').alias('porcentaje_missings'))
 
        # Crear un DataFrame temporal con los resultados
        temp = media.join(maximo, on=llave_temporal).join(minimo, on=llave_temporal).join(missings, on=llave_temporal)
        temp = temp.withColumn('variable', F.lit(columna))
 
        # Añadir los resultados a la lista de resultados
        resultados.append(temp)
 
    # Concatenar todos los DataFrames de resultados
    resultados_df = resultados[0]
    for res in resultados[1:]:
        resultados_df = resultados_df.union(res)
 
    return resultados_df  
  

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_inputs_vf2')
df = df.filter(F.col('flgrccmay1000may6u12') == 0)

# COMMAND ----------

spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
df_bcp = df.toPandas()
df_bcp['CODMES_PROD'] = df_bcp['CODMES_PROD'].astype('int')

# COMMAND ----------

df_bcp['PD_PAS'] = df_bcp['PD_PAS'].astype('float')
df_bcp['PD_DEM'] = df_bcp['PD_DEM'].astype('float')
df_bcp['PD_RCC'] = df_bcp['PD_RCC'].astype('float')
df_bcp['PD_ML'] = df_bcp['PD_ML'].astype('float')

#=============================== CÁLCULO DE LA PD CAL ====================================#

# PD Modulares

df_bcp['PD_ML_A3']  =  df_bcp['PD_ML'].fillna(df_bcp['PD_ML'].mean()).apply(lambda x:   logaritmic(x, 0.919240,   3.249732))
df_bcp['PD_PAS_A2'] =  df_bcp['PD_PAS'].fillna(df_bcp['PD_PAS'].mean()).apply(lambda x:  cuadratic(x, 6.283030,  -0.641820))
df_bcp['PD_DEM_A1'] =  df_bcp['PD_DEM'].fillna(df_bcp['PD_DEM'].mean()).apply(lambda x:     linear(x, 23.256001, -1.055584))
           
df_bcp['XB_COMB'] = -2.745306 +  0.640600*df_bcp.PD_PAS_A2 + 0.525691*df_bcp.PD_DEM_A1 + 0.293006*df_bcp.PD_ML_A3
df_bcp['PD_COMB'] = df_bcp['XB_COMB'].apply(lambda x: 1/(1 + exp(-x)))

###########################################################################################

# Drivers

# Drivers
def function1(x):
  if x == 'TERCERA':
    return 	-0.314906
  elif x == 'CUARTA':
    return 	0.735390
  elif x == 'MISSING':
    return 	0.663709
  elif x == 'SIN SUNAT':
    return 	1.017700
  else:
    return np.nan
  
df_bcp['sunat_CATEGORIASUNAT'] = df_bcp.sunat_CATEGORIASUNAT.fillna('MISSING')
df_bcp['sunat_CATEGORIASUNAT_num'] = df_bcp.sunat_CATEGORIASUNAT.apply(lambda x: function1(x))

df_bcp['XB_DRIVERS'] = -0.346934 +  0.868869*df_bcp.XB_COMB + 0.418654*df_bcp.sunat_CATEGORIASUNAT_num
df_bcp['PD_DRIVERS'] = df_bcp['XB_DRIVERS'].apply(lambda x: 1/(1 + exp(-x)))

###########################################################################################

# Proforma

df_bcp['MTODESEMBOLSADO'] = pd.to_numeric(df_bcp.MTODESEMBOLSADO)

df_bcp['MTODESEMBOLSADO_ABONOS_12'] = pd.to_numeric(df_bcp.MTODESEMBOLSADO)/df_bcp.trxPas_MTOTOTALABONOS_meanPrev12
df_bcp['MTODESEMBOLSADO_ABONOS_12_capped'] = df_bcp['MTODESEMBOLSADO_ABONOS_12'].apply(lambda x: capping_var(x, 16.87267260500286, -6.707203230623418))
df_bcp['MTODESEMBOLSADO_ABONOS_12_A1']     = df_bcp['MTODESEMBOLSADO_ABONOS_12_capped'].apply(lambda x: linear(x, 8.343902e-02, -0.419784) if ~np.isnan(x) else -2.631546198365262)

df_bcp['XB_PROFORMA1'] = -0.157035 +  0.961085*df_bcp.XB_DRIVERS + 0.481442*df_bcp.MTODESEMBOLSADO_ABONOS_12_A1
df_bcp['PD_PROFORMA1'] = df_bcp['XB_PROFORMA1'].apply(lambda x: 1/(1 + exp(-x)))

df_bcp['XB_CAL'] = 0.068987 +  0.797290*df_bcp.XB_PROFORMA1
df_bcp['PD_CAL'] = df_bcp['XB_CAL'].apply(lambda x: 1/(1 + exp(-x)))

###########################################################################################

df_bcp.loc[df_bcp.sunat_CATEGORIASUNAT.isin(['TERCERA']), 'FLG_CATEGORIA'] = 3
df_bcp.loc[df_bcp.sunat_CATEGORIASUNAT.isin(['CUARTA']), 'FLG_CATEGORIA'] = 4
df_bcp.loc[~(df_bcp.sunat_CATEGORIASUNAT.isin(['TERCERA','CUARTA'])), 'FLG_CATEGORIA'] = 0

df = spark.createDataFrame(df_bcp)

b0_opt = 0.3434
b1_opt = 1.0421

b0_cuarta = 0.6055
b1_cuarta = 1.1048

b0_tercera = 0.3547
b1_tercera = 1.0343


cond_reenganche = (F.col('FLG_REENGANCHE') == 1)
cond_cuarta = (F.col('FLG_CATEGORIA') != 3) & (F.col('FLG_REENGANCHE') != 1)
cond_tercera = (F.col('FLG_CATEGORIA') == 3) & (F.col('FLG_REENGANCHE') != 1)

df = df.withColumn("XB_CAL_OPT",F.when(cond_reenganche,b0_opt + b1_opt*F.col("XB_CAL")).otherwise(
                                F.when(cond_cuarta, b0_cuarta + b1_cuarta*F.col("XB_CAL")).otherwise(
                                F.when(cond_tercera, b0_tercera + b1_tercera*F.col("XB_CAL")).otherwise(None))))


df = df.withColumn('PD_CAL_OPT', 1 / (1 + F.exp(-F.col('XB_CAL_OPT'))))
df = df.withColumn('PD_CAL_OPT', F.col('PD_CAL_OPT').cast('float'))

df = df.withColumn('FLG_PASIVOS_1000_3_6', F.when((F.col('expPas_MTOSALDOPROMEDIOVIGSOL_1000_countPrev6') >= 3) &
                                                  (F.col('expPas_MTOSALDOPROMEDIOVIGSOL_1000_countPrev6').isNotNull()), 1).otherwise(0))

df = df.withColumnRenamed('FLG_CATEGORIA','FLG_CATEGORIA_TOBE')


df = df.withColumn('FLG_CATEGORIA', F.when(F.col('sunat_CATEGORIASUNAT').isNull(), 0).otherwise(F.col('sunat_CATEGORIASUNAT')))
df = df.withColumn('FLG_CATEGORIA', F.when(F.col('sunat_CATEGORIASUNAT') == 'TERCERA', 3).otherwise(F.col('FLG_CATEGORIA')))
df = df.withColumn('FLG_CATEGORIA', F.when(F.col('sunat_CATEGORIASUNAT') == 'CUARTA', 4).otherwise(F.col('FLG_CATEGORIA')))


df = df.withColumn('FLG_PAUTA', F.when((F.col('trxPas_MTOTOTALTRX_meanPrev12') >= 1000) &
                                       (F.col('expPas_MTOSALDOPROMEDIOVIGSOL_meanPrev12') >= 1000) &\
                                       (F.col('FLG_PASIVOS_1000_3_6') == 1), 1).otherwise(0))


write_to_storage_partitioned(df,
                             tableName = "universo_alpha_edgar_alphapas_caltobe",
                             partitionField = "CODMES_PROD",
                             dropOld = True,
                             squad = "pilotos", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
                             location = None,
                             npart = 20)


# COMMAND ----------

control_calidad_spark(spark.table('catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.universo_alpha_edgar_alphapas_caltobe'), 'CODMES_PROD', features=['PD_CAL_OPT_V2']).orderBy('CODMES_PROD').toPandas()

# COMMAND ----------



# COMMAND ----------



