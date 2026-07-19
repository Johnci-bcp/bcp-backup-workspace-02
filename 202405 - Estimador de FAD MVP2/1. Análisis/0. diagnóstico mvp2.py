# Databricks notebook source
# MAGIC %md
# MAGIC ### Librerías

# COMMAND ----------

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

pd.set_option('display.float_format', lambda x: '%.2f' % x)

# COMMAND ----------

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

# MAGIC %md
# MAGIC ## Análisis de performance nuevo estimador

# COMMAND ----------

df1 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.HM_FLUJOS_fad_mvp2_ff")

# COMMAND ----------

df1 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.HM_FLUJOS_fad_mvp2_ff").select('codmes_prod', 'codclaveunicocli', 'codclavecic', 'codclavecuc', 'categoria_v2', 'prediction')
df2 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.HM_FLUJOS_features_mvp2_v2")

df = df1.join(df2, on = ['codmes_prod', 'codclaveunicocli', 'codclavecic', 'codclavecuc'], how = 'left')


# COMMAND ----------


pddf_mvp2 = df.toPandas()

pddf_mvp2["prediction"] = pd.to_numeric(pddf_mvp2.prediction)
pddf_mvp2["fad"] = pd.to_numeric(pddf_mvp2.fad)
pddf_mvp2["codmes_flujo"] = pd.to_numeric(pddf_mvp2.codmes_flujo)
pddf_mvp2["precision"] = (pddf_mvp2["prediction"]/pddf_mvp2["fad"]) - 1



# COMMAND ----------

np.percentile(pddf_mvp2['fad'].dropna(), 95)

# COMMAND ----------

pddf_mvp2 = pddf_mvp2[(pddf_mvp2.fad > 100) & (pddf_mvp2.fad < np.percentile(pddf_mvp2['fad'].dropna(), 95))]
pddf_mvp2 = pddf_mvp2[(pddf_mvp2.categoria_v2 == '1_2') & (pddf_mvp2.codmes_flujo.between(202401, 202404))].copy()


# COMMAND ----------

df_mvp1 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.HM_FLUJOS_fad_mvp1")
pddf_mvp1 = df_mvp1.toPandas()

pddf_mvp1["prediction_simulacion"] = pd.to_numeric(pddf_mvp1.prediction_simulacion)
pddf_mvp1["FAD"] = pd.to_numeric(pddf_mvp1.FAD)
pddf_mvp1["CODMES_FLUJO"] = pd.to_numeric(pddf_mvp1.CODMES_FLUJO)
pddf_mvp1["precision"] = (pddf_mvp1["prediction_simulacion"]/pddf_mvp1["FAD"]) - 1

pddf_mvp1["categoria_v2"] = np.where(pddf_mvp1["CATEGORIA"].isin(["1.LEVANTAMIENTO_SALEFORCE", "2.LEVANTAMIENTO_NO_SALEFORCE"]), "1_2", "3_4")
pddf_mvp1 = pddf_mvp1[(pddf_mvp1.FAD > 100) & (pddf_mvp1.FAD < np.percentile(pddf_mvp1['FAD'].dropna(), 95))]
pddf_mvp1 = pddf_mvp1[(pddf_mvp1.categoria_v2 == '1_2') & (pddf_mvp1.CODMES_FLUJO.between(202401, 202404))].copy()


# COMMAND ----------

pddf_mvp1.to_csv('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD MVP2/HM_FLUJOS_fad_mvp1.csv')
pddf_mvp2.to_csv('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD MVP2/HM_FLUJOS_fad_mvp2.csv')


# COMMAND ----------


pddf_mvp1['rank_MTOSALDOPROMEDIOVIGSOL_meanPrev12'] = calcular_rango(pddf_mvp1, 'MTOSALDOPROMEDIOVIGSOL_meanPrev12', [1_000, 5_000, 10_000, 20_000, 45_000, 90_000])
pddf_mvp1['rank_precision'] = calcular_rango(pddf_mvp1, 'precision', [x/100 for x in range(-350, 350, 25)])

pddf_mvp2['rank_MTOSALDOPROMEDIOVIGSOL_meanPrev12'] = calcular_rango(pddf_mvp2, 'MTOSALDOPROMEDIOVIGSOL_meanPrev12', [1_000, 5_000, 10_000, 20_000, 45_000, 90_000])
pddf_mvp2['rank_precision'] = calcular_rango(pddf_mvp2, 'precision', [x/100 for x in range(-350, 350, 25)])


# COMMAND ----------

pddf_mvp2.columns.tolist()

# COMMAND ----------

pddf_mvp1.groupby('rank_precision').size().reset_index(name='count')

# COMMAND ----------

#define_over_sub(pddf_mvp2, 'prediction', 'fad')
#define_over_sub(pddf_mvp2, 'prediction', 'fad', segment_column = 'rank_MTOSALDOPROMEDIOVIGSOL_meanPrev12')
define_over_sub(pddf_mvp2, 'prediction', 'fad', segment_column = 'sector')


# COMMAND ----------

#define_over_sub(pddf_mvp1, 'prediction_simulacion', 'FAD')
#define_over_sub(pddf_mvp1, 'prediction_simulacion', 'FAD', segment_column = 'rank_MTOSALDOPROMEDIOVIGSOL_meanPrev12')
define_over_sub(pddf_mvp1, 'prediction_simulacion', 'FAD', segment_column = 'SECTOR')

