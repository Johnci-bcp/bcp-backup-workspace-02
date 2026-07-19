# Databricks notebook source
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


