# Databricks notebook source
# DBTITLE 1,Logging Helper
from pyspark.sql import functions as F

def log_error(job_name, pipeline_stage, source_file, error_message):
    df_err = spark.createDataFrame(
        [(job_name, pipeline_stage, source_file, error_message)],
        ["job_name", "pipeline_stage", "source_file", "error_message"]
    ).withColumn("error_timestamp", F.current_timestamp())

    (
        df_err.write
             .mode("append")
             .saveAsTable("health_catalog.logs.etl_errors")
    )


# COMMAND ----------

# DBTITLE 1,Bronze Layer – Auto Loader Ingestion with Error Logging
from pyspark.sql.functions import col, current_timestamp

# CONFIG

job_name = "bronze_auto_loader"
pipeline_stage = "bronze_raw"

raw_s3_root = "s3://health-analytics-umesh/raw/health_records/"
schema_path     = "s3://health-analytics-umesh/system/autoloader/bronze_patient_records/schema"
checkpoint_path = "s3://health-analytics-umesh/system/autoloader/bronze_patient_records/checkpoints"

catalog_name = "health_catalog"
raw_schema_name = "raw"
bronze_table_name = "patient_records"

spark.sql(f"USE CATALOG {catalog_name}")
spark.sql(f"USE SCHEMA {raw_schema_name}")

# BRONZE INGESTION WITH LOGGING

try:
    df_stream = (
        spark.readStream
            .format("cloudFiles")
            .option("cloudFiles.format", "csv")
            .option("cloudFiles.schemaLocation", schema_path)
            .option("header", "true")
            .option("inferSchema", "true")
            .load(raw_s3_root)
            .withColumn("source_file", col("_metadata.file_path"))
            .withColumn("ingest_ts", current_timestamp())
    )

    query = (
        df_stream.writeStream
            .format("delta")
            .option("checkpointLocation", checkpoint_path)
            .outputMode("append")
            .trigger(once=True)
            .table(f"{catalog_name}.{raw_schema_name}.{bronze_table_name}")
    )

    query.awaitTermination()

except Exception as e:
    log_error(
        job_name=job_name,
        pipeline_stage=pipeline_stage,
        source_file=raw_s3_root,
        error_message=str(e)
    )
    raise  # IMPORTANT: still fail the job visibly


# COMMAND ----------

# MAGIC %sql
# MAGIC USE CATALOG health_catalog;
# MAGIC SELECT source_file, ingest_ts, * 
# MAGIC FROM raw.patient_records
# MAGIC LIMIT 10;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC USE CATALOG health_catalog;
# MAGIC
# MAGIC SELECT *
# MAGIC FROM raw.patient_records
# MAGIC LIMIT 5;
# MAGIC

# COMMAND ----------

# DBTITLE 1,checking the total count of rows
# MAGIC %sql
# MAGIC SELECT COUNT(*) AS total_rows
# MAGIC FROM health_catalog.raw.patient_records;
# MAGIC