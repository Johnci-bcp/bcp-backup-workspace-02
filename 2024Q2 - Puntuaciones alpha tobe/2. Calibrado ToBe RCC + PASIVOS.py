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
df = df.filter(F.col('flgrccmay1000may6u12') == 1)

# COMMAND ----------

df = df.withColumn("SEGMENTOEXPERIENCIA", F.when(F.col("SEGMENTOEXPERIENCIA") == "ALTA EXPERIENCIA",
                                                 F.lit("ALTA_EXPERIENCIA")) 
                                      .otherwise(F.lit("BAJA_EXPERIENCIA")))

df = df.withColumn("FLG_DEUDA_PYME_1000" , F.when(F.col("expRCC_DEUDA_PYME_VIGENTE_meanPrev12") >= 1000, 1).otherwise(0))

df = df.withColumn("FLG_DEUDA_PYME_1000" ,
                                       F.when(F.col("expRCC_DEUDA_PYME_VIGENTE_meanPrev12") >= 1000, 1) \
                                        .otherwise(0)
                                      )

df = df.withColumn("FLG_ABONOS_30000" ,
                                       F.when(F.col("trxPas_MTOTOTALABONOS_meanPrev12") >= 30000, 1) \
                                        .otherwise(0)
                                      )

df = df.withColumn("SEG_EXP_DEUDA_ABONOS",
                                       F.when(
                                         (F.col("FLG_DEUDA_PYME_1000") == 0) &
                                         (F.col("SEGMENTOEXPERIENCIA") == "BAJA_EXPERIENCIA"),
                                         F.lit("DEUDAPYME_MENOR_1000_BAJAEXP")
                                       ) \
                                       .otherwise(
                                           F.when(
                                           (F.col("FLG_DEUDA_PYME_1000") == 0) &
                                           (F.col("SEGMENTOEXPERIENCIA") == "ALTA_EXPERIENCIA"),
                                           F.lit("DEUDAPYME_MENOR_1000_ALTAEXP")
                                         ) \
                                         .otherwise(
                                            F.when(
                                              (F.col("FLG_DEUDA_PYME_1000") == 1) &
                                              (F.col("FLG_ABONOS_30000") == 0),
                                              F.lit("DEUDAPYME_1000_ABONOS_MENOR_30000")
                                            ) \
                                           .otherwise(
                                              F.when(
                                                (F.col("FLG_DEUDA_PYME_1000") == 1) &
                                                (F.col("FLG_ABONOS_30000") == 1),
                                                F.lit("DEUDAPYME_1000_ABONOS_30000")
                                              ) \
                                              .otherwise(F.lit(None))
                                            )
                                          )
                                        )
                                      )

# Se unen 2 segmentos segun recomendacion de Seguimiento
lst_segmentos_unificados = ["DEUDAPYME_MENOR_1000_BAJAEXP", "DEUDAPYME_1000_ABONOS_MENOR_30000"]
df = df.withColumn("SEG_EXP_DEUDA_ABONOS_NEW",
                                       F.when(F.col("SEG_EXP_DEUDA_ABONOS").isin(lst_segmentos_unificados),
                                              "SINDEUDABAJAEXP_CONDEUDABAJOABO"
                                             ) \
                                        .otherwise(F.col("SEG_EXP_DEUDA_ABONOS"))
                                          )

# Se modifica el tipo de dato del flag de reenganche 
df = df.withColumn("FLG_REENGANCHE", F.col("FLG_REENGANCHE").cast("int"))


df = df.withColumn("SEG_EXP_DEUDA_ABONOS_PAS",
                                       F.when(
                                         (F.col("expPas_MTOSALDOPROMEDIOVIGSOL_meanPrev12") < 1000) |
                                         (F.col("trxPas_MTOTOTALABONOS_meanPrev12") < 1000),
                                         "BAJOPAS_BAJOABO"
                                       ).otherwise(
                                        F.col("SEG_EXP_DEUDA_ABONOS_NEW")
                                       )
                                      )

df = df.withColumn("SEG_EXP_DEUDA_ABONOS_PAS_REENG",
                                       F.when(
                                         F.col("FLG_REENGANCHE") == 1,
                                         F.when(
                                          (F.col("expPas_MTOSALDOPROMEDIOVIGSOL_meanPrev12") < 1000) |
                                          (F.col("trxPas_MTOTOTALABONOS_meanPrev12") < 1000),
                                          "REENG_BAJOPAS_BAJOABO"
                                         ).otherwise(
                                          "REENG_CONPAS_CONABO"
                                         )
                                       ).otherwise(
                                        F.col("SEG_EXP_DEUDA_ABONOS_PAS")
                                       )
                                      )

# COMMAND ----------

spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
pddf = df.toPandas()
pddf['CODMES_PROD'] = pddf['CODMES_PROD'].astype('int')

# COMMAND ----------

pddf.isnull().sum() # Hay 9 registros que no tienen pd rcc y 4 sin pd dem
pddf[pddf.PD_RCC.isnull()]

pddf = pddf[~pddf.PD_RCC.isnull()]
pddf = pddf[~pddf.PD_ML.isnull()]

pddf['PD_ML']  = pddf['PD_ML'].astype('float').fillna(pddf['PD_ML'].mean())
pddf['PD_DEM'] = pddf['PD_DEM'].astype('float').fillna(pddf['PD_DEM'].mean())
pddf['PD_PAS'] = pddf['PD_PAS'].astype('float').fillna(pddf['PD_PAS'].mean())
pddf['PD_RCC'] = pddf['PD_RCC'].astype('float').fillna(pddf['PD_RCC'].mean())

""" CALCULO DE LA PD CAL"""
pddf['PD_PAS'] = pddf['PD_PAS'].astype('float')
pddf['XB_COMB'] = -3.69252949 + 6.31434679*pddf['PD_DEM'] + 0.92023559*pddf['PD_PAS'] + 3.68486769*pddf['PD_ML'] + 0.4941789*pddf['PD_RCC']

def function1(x):
  if x == 'SUR':
    return 	-0.153069
  elif x == 'LIMA_NORTE':
    return 	-0.066203
  elif x == 'LIMA_CENTRO':
    return 	0.149005
  elif x == 'CENTRO_SUR':
    return 	-0.332750
  elif x == 'NORTE':
    return 	-0.218843
  elif x == 'SELVA':
    return 	0.152108
  elif x == 'CENTRO':
    return 	0.065458
  elif x == 'LIMA_SUR':
    return 	0.217019
  elif x == 'LIMA_ESTE':
    return 	0.074789
  elif x == 'LIMA_MODERNA':
    return 	-0.079648
  elif x == 'CALLAO':
    return 	0.262053
  elif x == 'MISSING':
    return 	0.327144
  elif x == 'ND':
    return 	0.875863 
  else:
    return np.nan
  
pddf['CAT_ZONA_APP_AGP_F']     = pddf.CAT_ZONA_APP_AGP_F.fillna('MISSING')
pddf['CAT_ZONA_APP_AGP_F_num'] = pddf.CAT_ZONA_APP_AGP_F.apply(lambda x: function1(x))

pddf.loc[pddf['expPas_MTOSALDOPROMEDIOVIGSOL_1000_countPrev12'] >= 9, "PASIVOS_1000_9_12"] = 1
pddf.loc[(pddf['expPas_MTOSALDOPROMEDIOVIGSOL_1000_countPrev12'] < 9) |
           (pddf['expPas_MTOSALDOPROMEDIOVIGSOL_1000_countPrev12'].isnull()), "PASIVOS_1000_9_12"] = 0

""" COMBINACIÓN CON DRIVERS """

pddf['XB_DRIVERS'] = 0.610198 + 1.130132*pddf['XB_COMB'] - 0.225049*pddf['PASIVOS_1000_9_12'] + 0.771557*pddf['CAT_ZONA_APP_AGP_F_num'] 

""" PROFORMA """

pddf['trxPas_MTOTOTALABONOS_meanPrev12_capped'] = pddf['trxPas_MTOTOTALABONOS_meanPrev12'].apply(lambda x: capping_var(x, 3453118.3649999998, 100))
pddf['MTODESEMBOLSADO_ABONOS_12'] = pd.to_numeric(pddf.MTODESEMBOLSADO)/pddf.trxPas_MTOTOTALABONOS_meanPrev12_capped
pddf['MTODESEMBOLSADO_ABONOS_12_capped'] = pddf['MTODESEMBOLSADO_ABONOS_12'].apply(lambda x: capping_var(x, 1500.0, 0.0009943207788848751))
pddf['MTODESEMBOLSADO_ABONOS_12_A3'] = pddf['MTODESEMBOLSADO_ABONOS_12_capped'].apply(lambda x: logaritmic(x, 0.4343873706065179, -0.8381233016110056) if ~np.isnan(x) else 1.0990068438123088)

coef = np.array([-0.57456   ,  0.8286546 ,  0.19079673]).tolist()

pddf['XB_PROF'] = coef[0] + coef[1]*pddf.XB_DRIVERS + coef[2]*pddf.MTODESEMBOLSADO_ABONOS_12_A3

pddf['XB_CAL'] = 1.779349 +  1.362902*pddf.XB_PROF
pddf['PD_CAL'] = pddf['XB_CAL'].apply(lambda x: 1/(1 + exp(-x)))

#####################################################################################################################

""" CALCULO DEL SEGMENTO PARA LOS NIVELES"""

# Primero: Ventana y limpiamos sunat

pddf.loc[pddf['sunat_CATEGORIASUNAT'].isnull(), "sunat_CATEGORIASUNAT"] = "SIN SUNAT"

pddf.loc[(pddf['sunat_CATEGORIASUNAT'] == "SIN SUNAT")| 
         (pddf['sunat_CATEGORIASUNAT'] == "CUARTA"), "CATEGORIASUNAT_2"] = "SIN_SUNAT/CUARTA"

pddf.loc[(pddf['sunat_CATEGORIASUNAT'] == "TERCERA"), "CATEGORIASUNAT_2"] = "TERCERA"

# Juntamos categorías

pddf.loc[pddf['SEG_EXP_DEUDA_ABONOS_PAS_REENG'] == 'DEUDAPYME_1000_ABONOS_30000', "CATEGORIA_PYME"] = "CATEGORIA_RIESGO_BAJO"
pddf.loc[(pddf['SEG_EXP_DEUDA_ABONOS_PAS_REENG'] == 'BAJOPAS_BAJOABO') |
           (pddf['SEG_EXP_DEUDA_ABONOS_PAS_REENG'] == "SINDEUDABAJAEXP_CONDEUDABAJOABO"), "CATEGORIA_PYME"] = "CATEGORIA_RIESGO_ALTO"
pddf.loc[pddf['SEG_EXP_DEUDA_ABONOS_PAS_REENG'] == 'DEUDAPYME_MENOR_1000_ALTAEXP', "CATEGORIA_PYME"] = "CATEGORIA_RIESGO_MEDIO"
pddf.loc[(pddf['SEG_EXP_DEUDA_ABONOS_PAS_REENG'] == 'REENG_CONPAS_CONABO') |
           (pddf['SEG_EXP_DEUDA_ABONOS_PAS_REENG'] == "REENG_BAJOPAS_BAJOABO"), "CATEGORIA_PYME"] = "CATEGORIA_REENGANCHE"

# Creamos los segmentos CUARTA Y REENGANCHE , CUARTA Y SIN REENGANCHE

pddf.loc[(pddf['CATEGORIASUNAT_2'] == "SIN_SUNAT/CUARTA") &
           (pddf['FLG_REENGANCHE'] == 1), "SEGMENTO_RIESGO_F"] = "SIN_SUNAT/CUARTA Y REENGANCHE"

pddf.loc[(pddf['CATEGORIASUNAT_2'] == "SIN_SUNAT/CUARTA") &
           (pddf['FLG_REENGANCHE'] != 1), "SEGMENTO_RIESGO_F"] = "SIN_SUNAT/CUARTA Y NO REENGANCHE"

# Tercera en estos tres niveles

pddf.loc[(pddf['CATEGORIASUNAT_2'] == "TERCERA") &
           (pddf['CATEGORIA_PYME'] == "CATEGORIA_REENGANCHE"), "SEGMENTO_RIESGO_F"] = "TERCERA Y REENGANCHE"

pddf.loc[(pddf['CATEGORIASUNAT_2'] == "TERCERA") &
           (pddf['CATEGORIA_PYME'] == "CATEGORIA_RIESGO_BAJO"), "SEGMENTO_RIESGO_F"] = "TERCERA Y RIESGO BAJO"

pddf.loc[(pddf['CATEGORIASUNAT_2'] == "TERCERA") &
           (pddf['CATEGORIA_PYME'] == "CATEGORIA_RIESGO_MEDIO"), "SEGMENTO_RIESGO_F"] = "TERCERA Y RIESGO MEDIO"

pddf.loc[(pddf['CATEGORIASUNAT_2'] == "TERCERA") &
           (pddf['CATEGORIA_PYME'] == "CATEGORIA_RIESGO_ALTO"), "SEGMENTO_RIESGO_F"] = "TERCERA Y RIESGO ALTO"

#df_bcp.shape[0]
#df_bcp.groupby(['SEGMENTO_RIESGO_F']).agg({'CODCLAVECUC':'count'}).sum()


pddf.loc[pddf['expRCC_DEUDA_PYMECONS_VIGENTE_1000_countPrev12'] >= 9, "DEUDA_PYMECONS_1000_9_12"] = 1
pddf.loc[pddf['expRCC_DEUDA_PYMECONS_VIGENTE_1000_countPrev12'] < 9, "DEUDA_PYMECONS_1000_9_12"] = 0

#df_bcp.groupby(['DEUDA_PYMECONS_1000_9_12']).agg({'CODCLAVECUC':'count'}).sum()

# UNA SEGMENTACION MAS

pddf.loc[(pddf['SEGMENTO_RIESGO_F'] == "SIN_SUNAT/CUARTA Y NO REENGANCHE") |
        ((pddf['SEGMENTO_RIESGO_F'] == "TERCERA Y RIESGO ALTO") &
         (pddf['DEUDA_PYMECONS_1000_9_12'] != 1)), "SEGMENTO_RIESGO_FINAL"] = "CUARTA NO REENGANCHE Y TERCERA RIESGO ALTO SIN DEUDA"

pddf.loc[(pddf['SEGMENTO_RIESGO_F'] == "SIN_SUNAT/CUARTA Y REENGANCHE"), "SEGMENTO_RIESGO_FINAL"] = "CUARTA Y REENGANCHE"

pddf.loc[(pddf['SEGMENTO_RIESGO_F'] == "TERCERA Y RIESGO ALTO") &
         (pddf['DEUDA_PYMECONS_1000_9_12'] == 1), "SEGMENTO_RIESGO_FINAL"] = "TERCERA Y RIESGO ALTO CON DEUDA"

pddf.loc[(pddf['SEGMENTO_RIESGO_F'] == "TERCERA Y REENGANCHE"), "SEGMENTO_RIESGO_FINAL"] = "TERCERA Y REENGANCHE"

pddf.loc[(pddf['SEGMENTO_RIESGO_F'] == "TERCERA Y RIESGO MEDIO"), "SEGMENTO_RIESGO_FINAL"] = "TERCERA Y RIESGO MEDIO"

pddf.loc[(pddf['SEGMENTO_RIESGO_F'] == "TERCERA Y RIESGO BAJO"), "SEGMENTO_RIESGO_FINAL"] = "TERCERA Y RIESGO BAJO"



# COMMAND ----------

df = spark.createDataFrame(pddf)

write_to_storage_partitioned(
    df.distinct(),
    tableName = f"universo_alpha_edgar_rccpas_temp1",
    partitionField="CODMES_PROD",
    dropOld=True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location=None,
    npart=20)

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_rccpas_temp1')

b0_opt_1 = 0.3523
b1_opt_1 = 1.0568

b0_opt_2 = 0.1518
b1_opt_2 = 1.0184

b0_opt_3 = 0.5777  
b1_opt_3 = 1.1014

b0_opt_4 = 0.2519
b1_opt_4 = 1.0359

b0_opt_5 = -0.0669
b1_opt_5 = 0.9928

b0_opt_6 = -0.7033
b1_opt_6 = 0.9636

cond_1 = (F.col('SEGMENTO_RIESGO_FINAL') == "CUARTA Y REENGANCHE")
cond_2 = (F.col('SEGMENTO_RIESGO_FINAL') == "TERCERA Y REENGANCHE")
cond_3 = (F.col('SEGMENTO_RIESGO_FINAL') == "CUARTA NO REENGANCHE Y TERCERA RIESGO ALTO SIN DEUDA")
cond_4 = (F.col('SEGMENTO_RIESGO_FINAL') == "TERCERA Y RIESGO ALTO CON DEUDA")
cond_5 = (F.col('SEGMENTO_RIESGO_FINAL') == "TERCERA Y RIESGO MEDIO")
cond_6 = (F.col('SEGMENTO_RIESGO_FINAL') == "TERCERA Y RIESGO BAJO")

df = df.withColumn("XB_CAL_OPT",F.when(cond_1, b0_opt_1  + b1_opt_1*F.col("XB_CAL")).otherwise(
                                F.when(cond_2, b0_opt_2  + b1_opt_2*F.col("XB_CAL")).otherwise(
                                F.when(cond_3, b0_opt_3  + b1_opt_3*F.col("XB_CAL")).otherwise(                                  
                                F.when(cond_4, b0_opt_4  + b1_opt_4*F.col("XB_CAL")).otherwise(                                  
                                F.when(cond_5, b0_opt_5  + b1_opt_5*F.col("XB_CAL")).otherwise(                                  
                                F.when(cond_6, b0_opt_6  + b1_opt_6*F.col("XB_CAL")).otherwise(None)))))))

df = df.withColumn('PD_CAL_OPT', 1 / (1 + F.exp(-F.col('XB_CAL_OPT'))))
df = df.withColumn('PD_CAL_OPT', F.col('PD_CAL_OPT').cast('float'))


df = df.withColumn("XB_CAL_OPT_V2",F.when(cond_1, b0_opt_1  + b1_opt_1*F.col("XB_CAL")).otherwise(
                                   F.when(cond_2, b0_opt_2  + b1_opt_2*F.col("XB_CAL")).otherwise(
                                   F.when(cond_3, b0_opt_3  + b1_opt_3*F.col("XB_CAL")).otherwise(  
                                   F.when(cond_4, b0_opt_4  + b1_opt_4*F.col("XB_CAL")).otherwise(F.col('XB_CAL'))))))

df = df.withColumn('PD_CAL_OPT_V2', 1 / (1 + F.exp(-F.col('XB_CAL_OPT_V2'))))
df = df.withColumn('PD_CAL_OPT_V2', F.col('PD_CAL_OPT_V2').cast('float'))


write_to_storage_partitioned(df,
                             tableName = "universo_alpha_edgar_alpharccpas_caltobe",
                             partitionField = "CODMES_PROD",
                             dropOld = True,
                             squad = "pilotos", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
                             location = None,
                             npart = 20)


# COMMAND ----------

spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_alpharccpas_caltobe').columns

# COMMAND ----------

control_calidad_spark(spark.table('catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.universo_alpha_edgar_alpharccpas_caltobe'), 'CODMES_PROD', features=['PD_CAL_OPT_V2']).orderBy('CODMES_PROD').toPandas()

# COMMAND ----------

spark.table('catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.universo_alpha_edgar_alpharccpas_caltobe').select('CODMES_PROD',
 'CODINTERNOCOMPUTACIONAL',
 'CODCLAVEUNICOCLI',
 'CODCLAVEOPECTA').groupby('CODMES_PROD').count().sort('CODMES_PROD').toPandas()

# COMMAND ----------

spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.universo_alpha_edgar_alpharccpas_caltobe').groupby('CODMES_PROD').count().sort('CODMES_PROD').toPandas()

# COMMAND ----------

spark.table('catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.universo_alpha_edgar_alpharccpas_caltobe').toPandas().to_csv('/Workspace/Users/jcaballerot@bcp.com.pe/2024Q2 - Puntuaciones alpha tobe/universo_alpha_edgar_alpharccpas_caltobe.csv', index = 0)

spark.table('catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.universo_alpha_edgar_alphapas_caltobe').toPandas().to_csv('/Workspace/Users/jcaballerot@bcp.com.pe/2024Q2 - Puntuaciones alpha tobe/universo_alpha_edgar_alphapas_caltobe.csv', index = 0)


