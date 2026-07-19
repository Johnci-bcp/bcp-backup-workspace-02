# Databricks notebook source
import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/jcaballerot@bcp.com.pe/bcp-coemmgr-monitoring/'))
from utils import *
from write_to_storage import *

# COMMAND ----------

df = spark.table('catalog_lhcl_prod_bcp.bcp_edv_fabseg.hm_harvest_alpha_top_comb_punctuated_drivers_leveled_recalculated')

alpha = df.filter(((F.col('PRODUCTO0_SEGUIMIENTO') == 'ALPHA') | (F.col('FLG_REENGANCHE') == 1)) &
                                 (F.col('SEGMENTO_INFO_NEW').isin(['RCC y Pasivos/Abonos', 'Activos BCP Pyme y Pasivos/Abonos'])) &
                                 (F.col('CLUSTER') == 'TOP') &
                                 (F.col('FLG_FEN') == 0) &
                                 (F.col('FLG_FRAUDE') == 0) &
                                 (F.col('FLG_REACTIVA') == 0) &
                                 (F.col('FLG_CRED_AGENTES') == 0) &
                                 (F.col('DEF_60_BLOQ_REF_0') == 0) &
                                 (F.col('TIPCLI') != 'CF') &
                                 (F.coalesce(F.col('VENTA_DISPONIBLE'), F.lit(0)) <= 90000) &
                                 (F.coalesce(F.col('DEUDA_PYMECONS_TOTAL_meanPrev12'), F.lit(0)) <= 90000) &
                                 (F.coalesce(F.col('MTOSALDOPROMEDIOVIGSOL_meanPrev12'), F.lit(0)) <= 90000))

alpha = alpha.filter(F.col('CODMES_PROD').between(202205, 202304))

pd_alpha = alpha.toPandas()

# COMMAND ----------

import pandas as pd
import string
 
def assign_segments(df, column, segments):
    """
    Assigns each value in a specified column of a DataFrame to a segment based on provided intervals,
    and labels each segment with letters in monotonic order (a, b, c, ...).
 
    Parameters:
    -----------
    df : pandas.DataFrame
        The input dataset.
    column : str
        The name of the column to segment.
    segments : list
        A list of numerical values defining the segment edges (including the leftmost and rightmost edges).
        For example, [0, 1, 2] defines segments: 0 <= x < 1, 1 <= x < 2.

    """
    # Remove duplicates and sort the segments
    segments = sorted(set(segments))
 
    # Check if the number of bins exceeds the number of available letters
    num_bins = len(segments) - 1
    letters = list(string.ascii_lowercase)
    if num_bins > len(letters):
        # Extend letters list to accommodate more bins
        letters = [f"{letters[i % 26]}{(i // 26) + 1}" for i in range(num_bins)]
    else:
        letters = letters[:num_bins]
 
    # Create labels for the segments with letters
    labels = [f"{letters[i]}. [{segments[i]} - {segments[i+1]}>" for i in range(num_bins)]
    return pd.cut(df[column], bins=segments, labels=labels, include_lowest=True, right=False)

# COMMAND ----------

import numpy as np
import pandas as pd
from scipy.stats import norm
 
def conformal_prediction_multiplicative(predicted_probabilities, target, confidence_level=0.95, epsilon=1e-6):
    """
    Aplica Conformal Prediction utilizando nonconformity scores con división entre p,
    y calcula intervalos de predicción aplicando factores multiplicativos sobre cada probabilidad.
 
    Parámetros:
    ----------
    predicted_probabilities : array-like
        Un array de probabilidades predichas por el modelo logístico.
    target : array-like
        Las etiquetas verdaderas (0 o 1) correspondientes a las predicciones.
 
    confidence_level : float, opcional, default=0.95
        El nivel de confianza para los intervalos de predicción. Debe ser un valor entre 0 y 1.
 
    epsilon : float, opcional, default=1e-6
        Una pequeña constante añadida para evitar divisiones por cero.
 
    Retorna:
    -------
    intervals : pandas.DataFrame
        Un DataFrame con las probabilidades predichas y los límites inferior y superior
        del intervalo de predicción al nivel de confianza especificado.
    """
 
    # Convertir las entradas a arrays de numpy
    predicted_probabilities = np.array(predicted_probabilities)
    target = np.array(target)
    alpha = 1 - confidence_level
 
    # Evitar divisiones por cero
    p = predicted_probabilities + epsilon
 
    # Paso 1: Calcular los nonconformity scores con división entre p
    nonconformity_scores = np.abs(target-predicted_probabilities)*(predicted_probabilities)*(1-predicted_probabilities)
 
    # Paso 2: Calcular el intervalo de confianza (li y ls) para los nonconformity scores
    # Asumiendo distribución normal de los nonconformity scores
    mean_nc = np.mean(nonconformity_scores)
    std_nc = np.std(nonconformity_scores, ddof=1)
    pc90 = np.percentile(nonconformity_scores, confidence_level*100)

    # Calcular el z-score para el nivel de confianza deseado
    z_score = norm.ppf(1 - alpha / 2)
 
    # Calcular li y ls
    lower_factor = mean_nc - z_score * std_nc
    upper_factor = mean_nc + z_score * std_nc
 
    # Ajustar las probabilidades predichas multiplicando por los factores
    lower_bound = predicted_probabilities - pc90
    upper_bound = predicted_probabilities + pc90
 
    # Asegurar que los límites estén dentro de [0, 1]
    lower_bound = np.clip(lower_bound, 0, 1)
    upper_bound = np.clip(upper_bound, 0, 1)
 
    print('factores: ', lower_factor, upper_factor)
    # Retornar los intervalos en un DataFrame
    intervals = pd.DataFrame({
        'Predicted Probability': predicted_probabilities,
        'Lower Bound': lower_bound,
        'Upper Bound': upper_bound
    })
 
    return intervals

# COMMAND ----------

pd_alpha['nonconformity_scores'] = np.abs(pd_alpha.DEF_60_BLOQ_REF_12-pd_alpha.PD12_GRANULAR_AJUSTE)*(pd_alpha.PD12_GRANULAR_AJUSTE)*(1-pd_alpha.PD12_GRANULAR_AJUSTE)

pd_alpha[['PD12_GRANULAR_AJUSTE', 'DEF_60_BLOQ_REF_12', 'nonconformity_scores']].head(10)


# COMMAND ----------

pd_alpha['nonconformity_scores'].describe()

# COMMAND ----------


pd_alpha[['Predicted Probability', 'Lower Bound', 'Upper Bound']] = conformal_prediction_multiplicative(pd_alpha.PD12_GRANULAR_AJUSTE, pd_alpha.DEF_60_BLOQ_REF_12, confidence_level=0.60)


# COMMAND ----------

pd.set_option('display.float_format', '{:.4f}'.format)

pd_alpha['Rango_PD12_GRANULAR_AJUSTE'] = assign_segments(pd_alpha, 'PD12_GRANULAR_AJUSTE', [0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.2, 1])

pd_alpha.groupby('Rango_PD12_GRANULAR_AJUSTE').agg({'CODCLAVECIC' : ['count'],
                                                    'DEF_60_BLOQ_REF_12' : ['mean'],
                                                   'Lower Bound' : ['mean'],
                                                   'PD12_GRANULAR_AJUSTE' : ['mean'],
                                                   'Upper Bound' : ['mean']}).reset_index()

