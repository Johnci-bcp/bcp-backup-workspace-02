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

# COMMAND ----------

import sys, os
sys.path.append(os.path.abspath('/Workspace/Repos/rodrigoaasencios@bcp.com.pe/fabpyme/'))
from utils import *
from write_to_storage import *

# COMMAND ----------


df1 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_fabseg.HM_FLUJOS_features_mvp2_v2")
df2 = spark.table("catalog_lhcl_prod_bcp.bcp_edv_rbmpymepilotos_001.HM_FLUJOS_fad_mvp2_ff")

# COMMAND ----------

df1.groupBy().agg( F.max('CODMES_FLUJO').alias('max') , F.min('CODMES_FLUJO').alias('min')).show()
df2.groupBy().agg( F.max('CODMES_FLUJO').alias('max') , F.min('CODMES_FLUJO').alias('min')).show()

# COMMAND ----------

def psi( df_in , list_vars , initial_period = 'initial', final_period = 'final' ):
  df_temp_0 = df_in[['period'] + list_vars]
  df_out = pd.DataFrame()
  for var in list_vars:
    print(str(list_vars.index(var))+'/'+str(len(list_vars))+':' + var)
    df_temp = df_temp_0[ df_temp_0[var].notna() ]
    df_temp['group_10']  = pd.qcut(df_temp[var],[0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1] , precision=1 ,duplicates='drop')
    #df_temp['group_10']  = pd.qcut(df_temp[var],[0,0.2,0.4,0.6,0.8,1] , precision=1 ,duplicates='drop')
    #### Init #####
    temp  = df_temp[ df_temp['period'] == 'initial']
    temp_agg_ini = temp.groupby(['group_10'])['period'].count()
    temp_agg_ini = temp_agg_ini.rename('ini')
    temp_agg_ini = temp_agg_ini / temp_agg_ini.sum()

    temp  = df_temp[ df_temp['period'] == 'final']
    temp_agg_fin = temp.groupby(['group_10'])['period'].count()
    temp_agg_fin = temp_agg_fin.rename('fin')
    temp_agg_fin = temp_agg_fin / temp_agg_fin.sum()

    temp_agg_2 = pd.concat([temp_agg_ini,temp_agg_fin],axis=1)
    temp_agg_2 = temp_agg_2.reset_index()

    temp_agg_2['psi'] = (temp_agg_2['fin']-temp_agg_2['ini']) * np.log( temp_agg_2['fin'] / temp_agg_2['ini'])

    temp_report = pd.DataFrame( {'feature': [var],'psi':  [temp_agg_2['psi'].sum()] })
    df_out = df_out.append(temp_report)
    
    ####### Metrics #######
    df_out['stability']=np.where( df_out['psi'] <0.1,'1. stable',
                                np.where( df_out['psi'] <0.2, '2. less stable','3. not stable' ))
    
  
  return df_out

# COMMAND ----------

df_psi = df1.join( df2.select('CODMES_FLUJO','CODCLAVECIC','PREDICTION') , on=['CODMES_FLUJO','CODCLAVECIC'] , how='left_outer' )

# COMMAND ----------

cbc = loadModel('/Workspace/Users/jcaballerot@bcp.com.pe/202405 - Estimador de FAD MVP2/2Q2024_estimador_fad_mvp2.cbc')

# COMMAND ----------

psi_features = cbc.feature_names_ + ['prediction']
print(psi_features)

# COMMAND ----------

df_pandas = df_psi.toPandas()

# COMMAND ----------

df_pandas['codmes_flujo'] = df_pandas['codmes_flujo'].astype('int')

# COMMAND ----------

#OOT : 202401 -202404 CODMES_FLUJO
#TRAIN-TEST : 202303>=
df_pandas['period'] = np.where( df_pandas['codmes_flujo'] >=202401,'final' , 
                               np.where(df_pandas['codmes_flujo'] >=202303,'initial','exclude' )) 
df_pandas_psi = df_pandas.loc[df_pandas['period'].isin(['initial','final']) ]
print(df_pandas_psi['period'].unique())

# COMMAND ----------

df_pandas_psi["categoria_v2"] = np.where(df_pandas_psi["categoria"].isin(["1.LEVANTAMIENTO_SALEFORCE", "2.LEVANTAMIENTO_NO_SALEFORCE"]), "1_2", "3_4")
df_pandas_psi_vf = df_pandas_psi[ df_pandas_psi['categoria_v2'].isin(["1_2"]) ]
print( df_pandas_psi_vf['categoria_v2'].unique())

# COMMAND ----------

# #pddf['prediction'] = np.exp(cbc.predict(pddf[cbc.feature_names_]))
# pddf["categoria_v2"] = np.where(pddf["categoria"].isin(["1.LEVANTAMIENTO_SALEFORCE", "2.LEVANTAMIENTO_NO_SALEFORCE"]), "1_2", "3_4")
# pddf["prediction"] = pd.to_numeric(pddf.prediction)
# pddf["fad"] = pd.to_numeric(pddf.fad)
# pddf["codmes_flujo"] = pd.to_numeric(pddf.codmes_flujo)

# COMMAND ----------

veamos = [x.lower() for x in  df_pandas_psi_vf.columns]
print(veamos)

# COMMAND ----------

df_pandas_psi_vf.columns = [x.lower() for x in  df_pandas_psi_vf.columns]

# COMMAND ----------

for column in df_pandas_psi_vf.columns:
    try:
        df_pandas_psi_vf[column] = df_pandas_psi_vf[column].astype('float')
    except:
        print(column)

# COMMAND ----------

psi_features = [x.lower() for x in psi_features]

# COMMAND ----------

df_pandas_psi_vf.head()

# COMMAND ----------

df_pandas_psi_vf['can_mto_tmo_tot_sol_prm_u9m'] = df_pandas_psi_vf['can_mto_tmo_tot_sol_prm_u9m'].astype('float')

# COMMAND ----------

df_pandas_psi_vf['can_mto_tmo_tot_sol_prm_u9m'].dtypes

# COMMAND ----------

oh_no = psi( df_pandas_psi_vf , psi_features , initial_period = 'initial', final_period = 'final' )

# COMMAND ----------

oh_no
