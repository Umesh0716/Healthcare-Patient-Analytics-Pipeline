# Databricks notebook source

# Silver Layer: patient_cleaned
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StringType, IntegerType, LongType, FloatType, DoubleType, DecimalType
)

# -------- CONFIG --------
catalog_name     = "health_catalog"
bronze_schema    = "raw"
silver_schema    = "processed"
bronze_table     = "patient_records"
silver_table     = "patient_cleaned"

# -------- USE CATALOG & SCHEMAS --------
spark.sql(f"USE CATALOG {catalog_name}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {silver_schema}")
spark.sql(f"USE SCHEMA {silver_schema}")

# -------- READ FROM BRONZE --------
df_bronze = spark.table(f"{catalog_name}.{bronze_schema}.{bronze_table}")

print("Bronze row count:", df_bronze.count())
print("Bronze columns:", df_bronze.columns)

# -------- STANDARDIZE COLUMN NAMES --------
def to_snake(name: str) -> str:
    return (
        name.strip()
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
            .replace("/", "_")
    )

df = df_bronze.toDF(*[to_snake(c) for c in df_bronze.columns])

# -------- TRIM STRING COLUMNS --------
string_cols = [f.name for f in df.schema.fields if isinstance(f.dataType, StringType)]
for c in string_cols:
    df = df.withColumn(c, F.trim(F.col(c)))

# -------- REMOVE DUPLICATES --------
df_dedup = df.dropDuplicates()


#  LABEL ENCODING FOR cp, exang, fbs  (HEART DATA)
# Cast cp, exang, fbs to integer safely
for c in ["cp", "exang", "fbs"]:
    if c in df_dedup.columns:
        df_dedup = df_dedup.withColumn(c, F.expr(f"try_cast(`{c}` AS INT)"))

# cp : chest pain type
# 0: typical angina, 1: atypical angina, 2: non-anginal pain, 3: asymptomatic
if "cp" in df_dedup.columns:
    df_dedup = df_dedup.withColumn(
        "cp_label",
        F.when(F.col("cp") == 0, "Typical angina")
         .when(F.col("cp") == 1, "Atypical angina")
         .when(F.col("cp") == 2, "Non-anginal pain")
         .when(F.col("cp") == 3, "Asymptomatic")
         .otherwise("Unknown chest pain")
    )

# fbs : fasting blood sugar
# 1: > 120 mg/dl (high), 0: normal
if "fbs" in df_dedup.columns:
    df_dedup = df_dedup.withColumn(
        "fbs_label",
        F.when(F.col("fbs") == 1, "High fasting blood sugar")
         .when(F.col("fbs") == 0, "Normal fasting blood sugar")
         .otherwise("Unknown fasting blood sugar")
    )

# exang : exercise induced angina
# 1: yes, 0: no
if "exang" in df_dedup.columns:
    df_dedup = df_dedup.withColumn(
        "exang_label",
        F.when(F.col("exang") == 1, "Exercise-induced angina")
         .when(F.col("exang") == 0, "No exercise-induced angina")
         .otherwise("Unknown exercise angina")
    )

# -------- HANDLE NULLS (GENERIC) --------
numeric_types = (IntegerType, LongType, FloatType, DoubleType, DecimalType)
numeric_cols = [f.name for f in df_dedup.schema.fields if isinstance(f.dataType, numeric_types)]
string_cols  = [f.name for f in df_dedup.schema.fields if isinstance(f.dataType, StringType)]

df_clean = df_dedup

# Fill numeric nulls with 0
for c in numeric_cols:
    df_clean = df_clean.withColumn(
        c,
        F.when(F.col(c).isNull(), F.lit(0)).otherwise(F.col(c))
    )

# Fill string nulls with 'unknown'
for c in string_cols:
    df_clean = df_clean.withColumn(
        c,
        F.when(F.col(c).isNull() | (F.col(c) == ""), F.lit("unknown")).otherwise(F.col(c))
    )

# -------- WRITE TO SILVER TABLE --------
(
    df_clean
    .write
    .mode("overwrite")
    .format("delta")
    .saveAsTable(f"{catalog_name}.{silver_schema}.{silver_table}")
)

print("✅ Silver table written:", f"{catalog_name}.{silver_schema}.{silver_table}")
print("✅ Silver row count:", spark.table(f"{catalog_name}.{silver_schema}.{silver_table}").count())
