import math
import json
import time
import argparse
from pyspark.sql import SparkSession
from pyspark.sql.types import IntegerType, FloatType, DoubleType
from pyspark.sql.functions import split, col, year, month, dayofmonth, hour, to_timestamp, radians, sin, cos, log, lit, when, udf
from pyspark.sql.functions import mean as _mean, stddev as _stddev
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml import Pipeline

def init_spark(app_name):
    return SparkSession.builder.appName(app_name).getOrCreate()

def load_data(spark, input_path):
    print(f"Reading data from: {input_path}")
    # Dynamically detect file type
    if input_path.lower().endswith(".parquet") or "parquet" in input_path.lower():
        print("Detected Parquet format.")
        df = spark.read.parquet(input_path)
    else:
        print("Detected CSV format.")
        df = spark.read.csv(input_path, header=True)
    return df

def preprocess_data(df):
    print("Starting data preprocessing...")
    # Select and cast columns
    df = df.select(
        # Date components
        # year(to_timestamp("DATE")).alias("year"),
        month(to_timestamp("DATE")).alias("month"),
        dayofmonth(to_timestamp("DATE")).alias("day"),
        hour(to_timestamp("DATE")).alias("hour"),

        # Cast numeric columns
        col("LATITUDE").cast(FloatType()),
        col("LONGITUDE").cast(FloatType()),
        col("ELEVATION").cast(FloatType()),

        # Raw string columns
        "WND", "CIG", "VIS", "TMP", "DEW", "SLP"
    )

    # Split columns to respective subcolumns
    df = df.select(
        "month", "day", "hour", "LATITUDE", "LONGITUDE", "ELEVATION",
        # Split WND
        split(col("WND"), ",").getItem(0).cast(IntegerType()).alias("wind_direction_angle"),
        split(col("WND"), ",").getItem(3).cast(IntegerType()).alias("wind_speed_rate"),
        # Split CIG
        split(col("CIG"), ",").getItem(0).cast(IntegerType()).alias("sky_ceiling_height"),
        # Split VIS
        split(col("VIS"), ",").getItem(0).cast(IntegerType()).alias("visibility_distance"),
        # Split TMP
        split(col("TMP"), ",").getItem(0).cast(IntegerType()).alias("air_temperature"),
        # Split DEW
        split(col("DEW"), ",").getItem(0).cast(IntegerType()).alias("dew_point_temperature"),
        # Split SLP
        split(col("SLP"), ",").getItem(0).cast(IntegerType()).alias("sea_level_pressure"),
    )

    # Filter invalid and out-of-range values
    cond = (
        (col("LATITUDE").between(-90, 90)) &
        (col("LONGITUDE").between(-179.99, 180)) &
        (col("ELEVATION").between(-400, 8850)) &
        (col("wind_direction_angle").between(0, 360)) &
        (col("wind_speed_rate").between(0, 900)) &
        (col("sky_ceiling_height").between(0, 22000)) &
        (col("visibility_distance").between(0, 160000)) &
        (col("air_temperature").between(-932, 618)) &
        (col("dew_point_temperature").between(-982, 368)) &
        (col("sea_level_pressure").between(8600, 10900)) &
        (col("LATITUDE") != 99999) &
        (col("LONGITUDE") != 999999) &
        (col("ELEVATION") != 9999) &
        (col("wind_direction_angle") != 999) &
        (col("wind_speed_rate") != 9999) &
        (col("sky_ceiling_height") != 99999) &
        (col("visibility_distance") != 999999) &
        (col("air_temperature") != 9999) &
        (col("dew_point_temperature") != 9999) &
        (col("sea_level_pressure") != 99999)
    )

    df = df.filter(cond)

    # Descale, Polar transform, Cyclical encoding, Log transform
    # Combine in one select() for maximum DAG efficiency
    df = df.select(
        # Cyclical date encodings
        sin(2 * math.pi * col("month") / 12).alias("month_sin"),
        cos(2 * math.pi * col("month") / 12).alias("month_cos"),
        sin(2 * math.pi * col("day") / 31).alias("day_sin"),
        cos(2 * math.pi * col("day") / 31).alias("day_cos"),
        sin(2 * math.pi * col("hour") / 24).alias("hour_sin"),
        cos(2 * math.pi * col("hour") / 24).alias("hour_cos"),

        # ELEVATION
        col("ELEVATION"),

        # Latitude/Longitude to polar
        (cos(radians(col("LATITUDE"))) * cos(radians(col("LONGITUDE")))).alias("x_coord"),
        (cos(radians(col("LATITUDE"))) * sin(radians(col("LONGITUDE")))).alias("y_coord"),
        sin(radians(col("LATITUDE"))).alias("z_coord"),

        # Wind direction cyclical encoding
        sin(2 * math.pi * col("wind_direction_angle") / 360).alias("wind_direction_angle_sin"),
        cos(2 * math.pi * col("wind_direction_angle") / 360).alias("wind_direction_angle_cos"),

        # Log transforms
        when(col("wind_speed_rate") > 0, log(col("wind_speed_rate"))).otherwise(log(lit(1))).alias("wind_speed_rate_log"),
        when(col("sky_ceiling_height") > 0, log(col("sky_ceiling_height"))).otherwise(log(lit(1))).alias("sky_ceiling_height_log"),
        when(col("visibility_distance") > 0, log(col("visibility_distance"))).otherwise(log(lit(1))).alias("visibility_distance_log"),

        # Descaled columns
        (col("air_temperature") / 10).alias("air_temperature"),
        (col("dew_point_temperature") / 10).alias("dew_point_temperature"),
        (col("sea_level_pressure") / 10).alias("sea_level_pressure")
    )

    # Standardize column names
    df = df.select([col(c).alias(c.lower()) for c in df.columns])

    return df

# Calculate percentage change (for logging)
def calculate_percent(numerator, denom):
    return round(numerator/denom*100, 2)

def split_and_scale_pipeline(df, output_path):
    print("Splitting df to train/val/test sets...")

    # Split dataset
    df_train, df_test = df.randomSplit([0.7, 0.3], seed=40)
    df_train, df_val = df_train.randomSplit([0.7, 0.3], seed=40)

    # Define features and target
    numeric_cols = [
        "elevation", "wind_speed_rate_log", "sky_ceiling_height_log",
        "visibility_distance_log", "dew_point_temperature", "sea_level_pressure"
    ]
    non_scaled_cols = [
        "month_sin", "month_cos", "day_sin", "day_cos",
        "hour_sin", "hour_cos",
        "wind_direction_angle_sin", "wind_direction_angle_cos"
    ]
    target_col = "air_temperature"

    print("Scaling relevant columns...")
    # Assemble numeric features
    assembler_numeric = VectorAssembler(inputCols=numeric_cols, outputCol="numeric_vec")

    # Scale numeric features
    scaler_numeric = StandardScaler(inputCol="numeric_vec", outputCol="numeric_vec_scaled",
                                    withMean=True, withStd=True)

    # Combine scaled numeric with non-scaled features
    assembler_features = VectorAssembler(
        inputCols=["numeric_vec_scaled"] + non_scaled_cols,
        outputCol="features_vec"
    )

    # Assemble target column and scale it
    assembler_target = VectorAssembler(inputCols=[target_col], outputCol="target_vec")
    scaler_target = StandardScaler(inputCol="target_vec", outputCol=f"{target_col}_scaled_vec",
                                   withMean=True, withStd=True)

    # Build pipeline
    pipeline = Pipeline(stages=[
        assembler_numeric,
        scaler_numeric,
        assembler_features,
        assembler_target,
        scaler_target
    ])

    # Fit pipeline on train dataset
    pipeline_model = pipeline.fit(df_train)

    # Transform train, val, test datasets
    df_train_transformed = pipeline_model.transform(df_train)
    df_val_transformed = pipeline_model.transform(df_val)
    df_test_transformed = pipeline_model.transform(df_test)

    # Extract scalar target values using UDF
    extract_udf = udf(lambda v: float(v[0]), DoubleType())

    df_train_transformed = df_train_transformed.withColumn(f"{target_col}_scaled",
                                                           extract_udf(col(f"{target_col}_scaled_vec")))
    df_val_transformed = df_val_transformed.withColumn(f"{target_col}_scaled",
                                                       extract_udf(col(f"{target_col}_scaled_vec")))
    df_test_transformed = df_test_transformed.withColumn(f"{target_col}_scaled",
                                                         extract_udf(col(f"{target_col}_scaled_vec")))

    # Select final columns
    final_cols = ["features_vec", target_col, f"{target_col}_scaled"]
    df_train_final = df_train_transformed.select(*final_cols)
    df_val_final = df_val_transformed.select(*final_cols)
    df_test_final = df_test_transformed.select(*final_cols)

    # Save feature names and scaler models
    feature_col_names = [f"{c}_scaled" for c in numeric_cols] + non_scaled_cols
    feature_json_path = f"{output_path}/feature_names.json"
    spark.sparkContext.parallelize([json.dumps(feature_col_names, indent=4)]).coalesce(1).saveAsTextFile(feature_json_path)

    return df_train_final, df_val_final, df_test_final

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-path", required=True, help="GCS path to input CSV or Parquet files")
    parser.add_argument("--output-path", required=True, help="GCS path for output Parquet data")
    args = parser.parse_args()

    spark = init_spark("air-temp-predict")
    start_time = time.time()

    df = load_data(spark, args.input_path)
    print(f"Loaded data schema:")
    df.printSchema()

    df = preprocess_data(df)
    df_train_final, df_val_final, df_test_final = split_and_scale_pipeline(df, args.output_path)

    print(f"Writing output to: {args.output_path}")
    df_train_final.write.mode("overwrite").parquet(f"{args.output_path}/df_train.parquet/")
    df_val_final.write.mode("overwrite").parquet(f"{args.output_path}/df_val.parquet/")
    df_test_final.write.mode("overwrite").parquet(f"{args.output_path}/df_test.parquet/")

    elapsed = time.time() - start_time
    print(f"Preprocessing complete. Total time: {elapsed:.2f}s")
