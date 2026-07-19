# Databricks notebook source

!pip3 install shap



# COMMAND ----------

#!pip install --upgrade numpy
!pip3 install numpy==1.24.4



# COMMAND ----------

import numpy as np
np.__version__

# COMMAND ----------

import shap

# COMMAND ----------

!pip uninstall numpy -y

# COMMAND ----------

!pip install numpy==1.24.4

# COMMAND ----------

!pip install numba
