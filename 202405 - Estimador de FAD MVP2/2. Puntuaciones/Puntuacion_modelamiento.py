# Databricks notebook source
# MAGIC %%capture
# MAGIC !pip install catboost

# COMMAND ----------

import catboost
import pickle

# load the model from disk
def loadModel(filename):
  loaded_model = pickle.load(open(filename, 'rb'))
  return loaded_model

from scipy.stats import spearmanr, pearsonr
 
def calculate_metrics(df, column1, column2, segment_column=None):
    # Crear una copia del dataframe para evitar modificar el original
    df = df.copy()
    # Reemplazar los missings por la media en las dos columnas especificadas
    df[column1].fillna(df[column1].mean(), inplace=True)
    df[column2].fillna(df[column2].mean(), inplace=True)
    # Inicializar el DataFrame de resultados
    results = pd.DataFrame()
 
    # Función para calcular las métricas
    def calc_metrics(sub_df):
        n = len(sub_df)
        pearson_corr, _ = pearsonr(sub_df[column1], sub_df[column2])
        r2 = pearson_corr**2
        r2spearman, _ = spearmanr(sub_df[column1], sub_df[column2])
        return pd.Series({'N': n, 'R2_Pearson': r2, 'R2_Spearman': r2spearman**2})
    # Si se proporciona un segmento, aplicar la función por segmento
    if segment_column and segment_column in df.columns:
        results = df.groupby(segment_column).apply(calc_metrics).reset_index()
    else:
        # Si no hay segmento, calcular las métricas para todo el dataframe
        metrics = calc_metrics(df)
        results = pd.DataFrame(metrics).transpose()
    return results

def define_over_sub(df, numerator_column, denominator_column, segment_column=None, cut = 0.25):
    # Calculate division
    division = df[numerator_column] / df[denominator_column]
    df['Division'] = division  # Temporary column to store division results
    # Determine segments based on the specified segment_column, if any
    if segment_column:
        segments = df[segment_column].unique()
    else:
        segments = [None]  # Use a list with None to handle the non-segmented case uniformly
    results = []  # Initialize an empty list to store results for each segment
    for segment in segments:
        # Filter df for the current segment, if segment_column is specified
        if segment_column:
            df_segment = df[df[segment_column] == segment]
        else:
            df_segment = df
        # Define labels for categorization
        labels = ['a. sub', f'b. +-{cut}', 'c. sobre']
        bins = [-float('inf'), 1 - cut, 1 + cut, float('inf')]
        # Categorize division into ranks within the segment
        df_segment['Rank'] = pd.cut(df_segment['Division'], bins=bins, labels=labels)
        # Count observations in each rank and calculate percentages
        count = df_segment['Rank'].value_counts().reset_index()
        count.columns = ['Rank', 'Count']
        total_count = count['Count'].sum()
        count['Percentage'] = (count['Count'] / total_count) * 100
        # Add segment information to the result, if applicable
        if segment_column:
            count['Segment'] = segment
        # Append the count DataFrame to results
        results.append(count)
    # Combine results from all segments into a single DataFrame
    final_results = pd.concat(results).reset_index(drop=True)
    # Sort the final results if segment_column is used, to ensure a consistent order
    if segment_column:
        final_results = final_results.sort_values(['Segment', 'Rank']).reset_index(drop=True)
    return final_results



# COMMAND ----------

import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

df1 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_mmgr.hm_matrizdeudorrccconsumo")
df2 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_mmgr.hm_matrizdeudorrccotradeuda")
df3 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_mmgr.hm_matrizdeudorrccotroconcepto")
df4 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_mmgr.hm_matrizdeudorrccproducto")




# COMMAND ----------

df1 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_mmgr.hm_matrizdeudorrccconsumo")
df1.columns

# COMMAND ----------

df5 = spark.table("catalog_lhcl_prod_bcp.BCP_UDV_INT_vu.H_DEUDORSBSDETALLE")
# df5 = spark.table("catalog_lhcl_prod_bcp.bcp_udv_int_vu.h_deudorsbs")

# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.HM_FLUJOS_features_bm")
sunat = spark.table("catalog_lhcl_prod_bcp.bcp_udv_ext_vu.H_PARTYEMPLEADOSUNAT").select(add_codmes_spark('codmespublicacion', 2).alias('CODMES_PROD'), 
'codclaveunicocli', 'ctdempleado').distinct()
sunat = sunat.groupby('CODMES_PROD', 'codclaveunicocli').agg(F.min(F.col('ctdempleado')).alias('numempleados'))

dfRes = df.join(sunat, on = ['CODMES_PROD', 'codclaveunicocli'], how = 'left')

write_to_storage_partitioned(
    dfRes,
    tableName = "HM_FLUJOS_features_mvp2",
    partitionField = "CODMES_PROD",
    dropOld = True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Agregando drivers de análisis

# COMMAND ----------

df = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.HM_FLUJOS_features_mvp2")
df = df.join(spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.mm_relacionadora_cli_py_f').select('CODCLAVECUC', 'CODINTERNOCOMPUTACIONAL'), on = 'codclavecuc', how = 'left')

df_pas = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_pasivos_saldos_prod").select(add_codmes_spark('codmes', +2).alias('CODMES_PROD'), 'codinternocomputacional', 'MTOSALDOPROMEDIOVIGSOL_meanPrev12')
df_rcc = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_rcc_deudas_prod_temp").select(add_codmes_spark('codmes', +3).alias('CODMES_PROD'), 'CODCLAVEUNICOCLI', 'DEUDA_VIGENTE_S_HIP_meanPrev12')

df = df.join(df_rcc, on = ['CODCLAVEUNICOCLI', 'CODMES_PROD'], how = 'left')
df = df.join(df_pas, on = ['CODINTERNOCOMPUTACIONAL', 'CODMES_PROD'], how = 'left')

write_to_storage_partitioned(
    df,
    tableName = "HM_FLUJOS_features_mvp2_v2",
    partitionField = "CODMES_PROD",
    dropOld = True,
    squad="fabrica", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)


# COMMAND ----------

cbc = loadModel('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD/2Q2024_estimador_fad_mvp2.cbc')
features = cbc.feature_names_

pddf = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.HM_FLUJOS_features_mvp2_v2").toPandas()

# COMMAND ----------


dff = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.development_base_est_alp_2024q1_train")
len(dff.columns)



# COMMAND ----------

diccionario = {elemento: elemento.lower() for elemento in features}
for x in features:
    pddf[x] = pddf[diccionario[x]]

pddf['prediction'] = np.exp(cbc.predict(pddf[cbc.feature_names_]))
pddf["categoria_v2"] = np.where(pddf["categoria"].isin(["1.LEVANTAMIENTO_SALEFORCE", "2.LEVANTAMIENTO_NO_SALEFORCE"]), "1_2", "3_4")
pddf["prediction"] = pd.to_numeric(pddf.prediction)
pddf["fad"] = pd.to_numeric(pddf.fad)
pddf["codmes_flujo"] = pd.to_numeric(pddf.codmes_flujo)


# COMMAND ----------

df_spark = spark.createDataFrame(pddf)


# COMMAND ----------


write_to_storage_partitioned(
    df_spark.select('codmes_prod',
    'codclaveunicocli',
    'codclavecic',
    'codclavecuc',
    'codme_venta',
    'codmes_flujo',
    'venta',
    'fad',
    'categoria_v2', 'prediction'),
    tableName = "HM_FLUJOS_fad_mvp2_ff",
    partitionField = "CODMES_PROD",
    dropOld = True,
    squad="pilotos", # herramientas, running, pilotos (dependiendo del squad se escribira en el esquema que le corresponda)
    location = None,
    npart = 20)
    

# COMMAND ----------


df1 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.HM_FLUJOS_fad_mvp2_ff").select('codmes_flujo', 'codclavecuc',  'prediction')
df2 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.est_fad_mvp_2_vf_mvp1_scored").select('codmes_flujo', 'codclavecuc',  F.col('prediction').alias('prediction_mod'))


# COMMAND ----------

dfRes = df1.join(df2, on = ['codmes_flujo', 'codclavecuc'], how = 'inner')
dfRes.count()


# COMMAND ----------

pddf = dfRes.toPandas()

# COMMAND ----------

# Definir los límites de los rangos
bins = [x for x in range(0, 102_000, 10000)]

# Crear una nueva columna 'rank_prediction' con los rangos
pddf['rank_prediction'] = pd.cut(pddf['prediction'], bins=bins)
pddf['rank_prediction_mod'] = pd.cut(pddf['prediction_mod'], bins=bins)

pddf.head()


# COMMAND ----------

dfRes.display(10)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Análisis de performance nuevo estimador

# COMMAND ----------

pd.set_option('display.float_format', lambda x: '%.2f' % x)
import pandas as pd
import numpy as np

def calcular_rango(df, columna, cortes):
    # Creamos las etiquetas para los rangos
    etiquetas = [f'{cortes[i]} - {cortes[i+1]}' for i in range(len(cortes)-1)]
    
    # Agregamos etiquetas para valores por debajo del límite inferior y por encima del límite superior
    etiquetas = [f'< {cortes[0]}'] + etiquetas + [f'> {cortes[-1]}']
    
    # Extendemos los cortes para incluir todos los valores
    cortes = [-np.inf] + cortes + [np.inf]
    
    # Usamos la función cut de pandas para calcular el rango de cada elemento
    return pd.cut(df[columna], bins=cortes, labels=etiquetas, include_lowest=True)


# COMMAND ----------

pddf['rank_MTOSALDOPROMEDIOVIGSOL_meanPrev12'] = calcular_rango(pddf, 'MTOSALDOPROMEDIOVIGSOL_meanPrev12', [1_000, 5_000, 10_000, 20_000, 45_000, 90_000])

# COMMAND ----------

np.percentile(pddf['fad'].dropna(), 95)

# COMMAND ----------

pddf = pddf[(pddf.fad > 100) & (pddf.fad < np.percentile(pddf['fad'].dropna(), 95))]

# COMMAND ----------

pd.set_option('display.max_rows', None)
#define_over_sub(pddf[pddf.categoria_v2 == '1_2'], 'prediction', 'fad', segment_column = 'codmes_flujo')
define_over_sub(pddf[pddf.categoria_v2 == '1_2'], 'prediction', 'fad', segment_column = 'rank_MTOSALDOPROMEDIOVIGSOL_meanPrev12')
# define_over_sub(pddf[pddf.categoria_v2 == '1_2'], 'prediction', 'fad')
#define_over_sub(pddf[(pddf.categoria_v2 == '1_2') & (pddf.codmes_flujo.between(202401, 202404))], 'prediction', 'fad', cut=0.25)
#define_over_sub(pddf[(pddf.categoria_v2 == '1_2') & (pddf.codmes_flujo.between(202401, 202404))], 'prediction', 'fad', cut=0.1)


# COMMAND ----------

calculate_metrics(pddf[pddf.categoria_v2 == '1_2'], 'prediction', 'fad', 'codmes_flujo')
# calculate_metrics(pddf[pddf.categoria_v2 == '1_2'], 'prediction', 'fad')
# calculate_metrics(pddf[(pddf.categoria_v2 == '1_2') & (pddf.codmes_flujo.between(202401, 202404))], 'prediction', 'fad')


# COMMAND ----------

    column1 = 'prediction'
    column2 = 'fad'
    # Crear una copia del dataframe para evitar modificar el original
    df = pddf[(pddf.categoria_v2 == '1_2') & (pddf.codmes_flujo.between(202401, 202404))].copy()
    # Reemplazar los missings por la media en las dos columnas especificadas
    df[column1].fillna(df[column1].mean(), inplace=True)
    df[column2].fillna(df[column2].mean(), inplace=True)
    # Inicializar el DataFrame de resultados
    results = pd.DataFrame()


# COMMAND ----------


    segment_column = None
    # Función para calcular las métricas
    def calc_metrics(sub_df):
        n = len(sub_df)
        pearson_corr, _ = pearsonr(sub_df[column1], sub_df[column2])
        r2 = pearson_corr**2
        r2spearman, _ = spearmanr(sub_df[column1], sub_df[column2])
        return pd.Series({'N': n, 'R2_Pearson': r2, 'R2_Spearman': r2spearman**2})
    
    # Si se proporciona un segmento, aplicar la función por segmento
    if segment_column and segment_column in df.columns:
        results = df.groupby(segment_column).apply(calc_metrics).reset_index()
    else:
        # Si no hay segmento, calcular las métricas para todo el dataframe
        metrics = calc_metrics(df)
        results = pd.DataFrame(metrics).transpose()
    results


# COMMAND ----------

df_cloudcalidad = control_calidad(pddf[pddf.categoria_v2 == '1_2'], 'codmes_flujo', features = ['prediction', 'fad'] + cbc.feature_names_)
df_cloudcalidad.to_csv('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD/calidad_HM_FLUJOS_features_mvp2.csv')


# COMMAND ----------

import pandas as pd
import numpy as np

def control_calidad(df, llave_temporal, features=None):
    # Si no se especifican características, usar todas las columnas del DataFrame (excepto la llave temporal)
    if features is None:
        features = [col for col in df.columns if col != llave_temporal]

    # Crear un DataFrame vacío para almacenar los resultados
    resultados = pd.DataFrame()

    # Para cada columna en la lista de características
    for columna in features:
        # Calcular la media, máximo, mínimo y porcentaje de missings
        media = df.groupby(llave_temporal)[columna].mean()
        maximo = df.groupby(llave_temporal)[columna].max()
        minimo = df.groupby(llave_temporal)[columna].min()
        missings = df[columna].isnull().groupby(df[llave_temporal]).mean()

        # Crear un DataFrame temporal con los resultados
        temp = pd.DataFrame({
            'variable': columna,
            'media': media,
            'maximo': maximo,
            'minimo': minimo,
            'porcentaje_missings': missings
        })

        # Añadir los resultados al DataFrame de resultados
        resultados = pd.concat([resultados, temp])

    # Resetear el índice del DataFrame de resultados
    resultados.reset_index(inplace=True)

    return resultados


# COMMAND ----------




