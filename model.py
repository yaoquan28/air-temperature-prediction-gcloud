# model.py
# -*- coding: utf-8 -*-
"""
Train multiple models from datasets stored as Parquet files.
using grid search on validation set for hyperparameter tuning.

Information about each parquet:
- Columns:
    - features_vec (VectorUDT): prebuilt feature vector
    - air_temperature (double/float): target in °C
    - air_temperature_scaled (double/float): standardized target
- File names:
    df_train.parquet, df_val.parquet, df_test.parquet


Example Spark Submit Command:
spark-submit   \
--master local[*]   \
--driver-memory 12g  \
--conf spark.serializer=org.apache.spark.serializer.KryoSerializer   \
--conf spark.kryoserializer.buffer.max=256m  \
 --conf spark.sql.files.maxPartitionBytes=64m   \
 --conf spark.sql.shuffle.partitions=200   \
 --conf spark.default.parallelism=200   \
 model.py   \
 --data-dir 'data/'  \
 --output-dir './outputs'\
"""

import argparse
import json
import os
import itertools
import matplotlib.pyplot as plt
import numpy as np

from pyspark.sql import SparkSession, DataFrame, functions as F
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator


def parse_args():
    p = argparse.ArgumentParser()
    # Either point to a directory with df_{train,val,test}.parquet
    p.add_argument("--data-dir", required=True,
                   help="Directory containing df_train.parquet, df_val.parquet, df_test.parquet.")
    # Where to write model + metrics
    p.add_argument("--output-dir", required=True, help="Directory to write model/metrics.")
    # Columns present in your parquet
    p.add_argument("--features-col", default="features_vec",
                   help="Name of vector column containing features.")
    p.add_argument("--label-col", default="air_temperature_scaled",
                   help="Target column to train on (e.g., air_temperature_scaled or air_temperature).")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    # Linear Regression params (used in grid)
    p.add_argument("--lr-max-iter", type=int, default=100, help="LinearRegression maxIter.")
    # Feature names JSON (optional override; defaults to <data-dir>/feature_names.json)
    p.add_argument("--feature-names-json", default=None,
                   help="Path to a JSON array of feature names (index order). "
                        "If omitted, uses <data-dir>/feature_names.json. "
                        "If not found or invalid, falls back to metadata.")
    return p.parse_args()


def start_spark(app_name="Models_from_Parquet"):
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )


def evaluate_on(df: DataFrame, pred_col="prediction", label_col="label"):
    evals = {}
    for metric in ["rmse", "mae", "r2"]:
        evaluator = RegressionEvaluator(metricName=metric, labelCol=label_col, predictionCol=pred_col)
        evals[metric] = float(evaluator.evaluate(df))
    return evals


def require_columns(df: DataFrame, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in DataFrame: {missing}")


# ------ Feature name helpers to either use feature names from json or extract from metadata in parquet files. ---------------------------
def _feature_names_from_metadata(df: DataFrame, features_col: str, n_features: int):
    """Fallback: extract names from Spark vector metadata, else f{idx}."""
    md = df.schema[features_col].metadata
    names_by_idx = {}
    if "ml_attr" in md and "attrs" in md["ml_attr"]:
        attrs = md["ml_attr"]["attrs"]
        for group in ("binary", "numeric", "nominal"):
            for a in attrs.get(group, []):
                names_by_idx[a["idx"]] = a["name"]
    return [names_by_idx.get(i, f"f{i}") for i in range(n_features)]


def _feature_names_from_json(path: str, n_features: int):
    """Load names from a JSON array; pad/truncate to n_features."""
    with open(path, "r") as f:
        data = json.load(f)
    if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
        raise ValueError("feature_names.json must be a JSON array of strings.")
    names = list(data)
    if len(names) != n_features:
        if len(names) > n_features:
            print(f"Warning: {path} has {len(names)} names but vector has {n_features}; truncating.")
            names = names[:n_features]
        else:
            print(f"Warning: {path} has {len(names)} names but vector has {n_features}; padding.")
            names.extend([f"f{i}" for i in range(len(names), n_features)])
    return names


def get_feature_names(train_df: DataFrame, features_col: str, n_features: int, json_path: str | None):
    """
    Prefer names from JSON if available; otherwise fall back to metadata.
    """
    if json_path is None:
        # default location inside data-dir
        json_path = ""  # will be replaced by caller with default

    if json_path and os.path.exists(json_path):
        try:
            names = _feature_names_from_json(json_path, n_features)
            print(f"Using feature names from JSON: {json_path}")
            return names
        except Exception as e:
            print(f"Warning: could not load feature names from {json_path}: {e}. Falling back to metadata.")

    print("Using feature names from Spark metadata (JSON not found/invalid).")
    return _feature_names_from_metadata(train_df, features_col, n_features)
# ----------------------------------------------------------------------------


def main():
    args = parse_args()
    spark = start_spark()
    spark.sparkContext.setLogLevel("ERROR")
    os.makedirs(args.output_dir, exist_ok=True)

    train_path = os.path.join(args.data_dir, "df_train.parquet")
    val_path = os.path.join(args.data_dir, "df_val.parquet")
    test_path = os.path.join(args.data_dir, "df_test.parquet")
    # default JSON path if not provided
    feature_names_path = args.feature_names_json or os.path.join(args.data_dir, "feature_names.json")

    print(f"Reading train parquet: {train_path}")
    print(f"Reading  val  parquet: {val_path}")
    print(f"Reading test parquet: {test_path}")

    train_df = spark.read.parquet(train_path)
    val_df = spark.read.parquet(val_path)
    test_df = spark.read.parquet(test_path)

    # Cache for performance
    train_df.cache()
    val_df.cache()
    test_df.cache()

    # Validate expected columns exist
    require_columns(train_df, [args.features_col, args.label_col])
    require_columns(val_df, [args.features_col, args.label_col])
    require_columns(test_df, [args.features_col, args.label_col])

    # Rename label for the estimator
    train_df = train_df.withColumnRenamed(args.label_col, "label")
    val_df = val_df.withColumnRenamed(args.label_col, "label")
    test_df = test_df.withColumnRenamed(args.label_col, "label")

    print(f"train count={train_df.count()}, val count={val_df.count()}, test count={test_df.count()}")

    # Evaluator for tuning
    rmse_evaluator = RegressionEvaluator(metricName="rmse", labelCol="label", predictionCol="prediction")

    # Linear Regression with Grid Search on Val
    reg_params = [0.0, 0.01, 0.1]
    elastic_params = [0.0, 0.5]
    grid_lr = [{
        'regParam': r,
        'elasticNetParam': e,
        'maxIter': args.lr_max_iter,
        'solver': 'l-bfgs'
    } for r, e in itertools.product(reg_params, elastic_params)]

    best_lr_model = None
    best_val_rmse_lr = float('inf')
    best_params_lr = {}
    for params in grid_lr:
        lr = LinearRegression(
            featuresCol=args.features_col,
            labelCol="label",
            predictionCol="prediction",
            **params
        )
        model = lr.fit(train_df)
        val_pred = model.transform(val_df)
        rmse = rmse_evaluator.evaluate(val_pred)
        if rmse < best_val_rmse_lr:
            best_val_rmse_lr = rmse
            best_lr_model = model
            best_params_lr = params

    if getattr(best_lr_model, "hasSummary", False):
        hist = list(getattr(best_lr_model.summary, "objectiveHistory", []))
        if hist:
            plt.figure()
            plt.plot(range(1, len(hist)+1), hist, marker='o')
            plt.xlabel('Iteration')
            plt.ylabel('Objective: Penalized Least-Squares Loss')
            plt.title('Linear Regression Training Objective History')
            plt.savefig(os.path.join(args.output_dir, 'lr_objective_history.png'))
            plt.close()
            print("Saved LR objective history plot.")
        else:
            print("No objective history to plot (likely solver='normal').")
    else:
        print("Model has no training summary; cannot plot objective history.")

    # Random Forest with Grid Search on Val
    num_trees = [20, 50]
    max_depth = [5, 10]
    grid_rf = [{'numTrees': n, 'maxDepth': d}
               for n, d in itertools.product(num_trees, max_depth)]

    best_rf_model = None
    best_val_rmse_rf = float('inf')
    best_params_rf = {}
    for params in grid_rf:
        rf = RandomForestRegressor(
            featuresCol=args.features_col,
            labelCol="label",
            predictionCol="prediction",
            **params
        )
        model = rf.fit(train_df)
        val_pred = model.transform(val_df)
        rmse = rmse_evaluator.evaluate(val_pred)
        if rmse < best_val_rmse_rf:
            best_val_rmse_rf = rmse
            best_rf_model = model
            best_params_rf = params

    # Plot feature importances for RF (using feature_names.json if present)
    if best_rf_model:
        importances = best_rf_model.featureImportances.toArray()
        names = get_feature_names(
            train_df,
            args.features_col,
            n_features=len(importances),
            json_path=feature_names_path
        )

        # Persist the names we actually used (handy for audit)
        try:
            with open(os.path.join(args.output_dir, "feature_names_used.json"), "w") as f:
                json.dump(names, f, indent=2)
        except Exception as e:
            print(f"Warning: could not write feature_names_used.json: {e}")

        # plot top-K so labels are readable
        K = min(30, len(importances))
        order = np.argsort(importances)[::-1][:K]
        plt.figure(figsize=(12, 6))
        plt.bar(range(K), importances[order])
        plt.xticks(range(K), [names[i] for i in order], rotation=60, ha="right")
        plt.ylabel("Importance")
        plt.title(f"Random Forest Feature Importances (top {K})")
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, "rf_feature_importances2.png"), dpi=200)
        plt.close()

    # -----------------------------
    # Evaluate and Save
    # -----------------------------
    metrics = {}

    # LR Metrics
    if best_lr_model:
        train_pred_lr = best_lr_model.transform(train_df)
        val_pred_lr = best_lr_model.transform(val_df)
        test_pred_lr = best_lr_model.transform(test_df)
        metrics['lr'] = {
            'params': best_params_lr,
            'train_metrics': evaluate_on(train_pred_lr),
            'val_metrics': evaluate_on(val_pred_lr),
            'test_metrics': evaluate_on(test_pred_lr)
        }
        model_dir_lr = os.path.join(args.output_dir, "model_lr_parquet")
        try:
            best_lr_model.write().overwrite().save(model_dir_lr)
        except Exception as e:
            print(f"Warning: could not save LR model to {model_dir_lr}: {e}")
        else:
            print(f"Saved LR model -> {model_dir_lr}")

        print("Sample LR predictions (label, prediction):")
        (test_pred_lr.select("label", "prediction")
                     .orderBy(F.rand(args.seed))
                     .show(20, truncate=False))

    # RF Metrics
    if best_rf_model:
        train_pred_rf = best_rf_model.transform(train_df)
        val_pred_rf = best_rf_model.transform(val_df)
        test_pred_rf = best_rf_model.transform(test_df)
        metrics['rf'] = {
            'params': best_params_rf,
            'train_metrics': evaluate_on(train_pred_rf),
            'val_metrics': evaluate_on(val_pred_rf),
            'test_metrics': evaluate_on(test_pred_rf)
        }
        model_dir_rf = os.path.join(args.output_dir, "model_rf_parquet")
        try:
            best_rf_model.write().overwrite().save(model_dir_rf)
        except Exception as e:
            print(f"Warning: could not save RF model to {model_dir_rf}: {e}")
        else:
            print(f"Saved RF model -> {model_dir_rf}")

        print("Sample RF predictions (label, prediction):")
        (test_pred_rf.select("label", "prediction")
                     .orderBy(F.rand(args.seed))
                     .show(20, truncate=False))


    print(json.dumps(metrics, indent=2, sort_keys=True), flush=True)

    metrics_path = os.path.join(args.output_dir, "metrics_parquet.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics -> {metrics_path}")

    spark.stop()


if __name__ == "__main__":
    main()
