## Overview:

A distributed machine learning pipeline for air temperature prediction using ~50GB of NOAA weather data, built with PySpark and Spark MLlib. The project includes scalable preprocessing, feature engineering, and regression modeling, deployed on Google Cloud Dataproc.

### Cloud execution (Google Cloud Dataproc)

#### Importing Data and Script into Google Cloud Storage (GSC)

Note that raw data not included in this repository due to size.
Download the NOAA 2024 dataset [here](https://www.ncei.noaa.gov/data/global-hourly/archive/csv/) and extract the .csv files into the the folder ./data/2024

```Google Cloud SDK Shell
gsutil -m cp <folder-path>/*.csv gs://<bucket-name>/input/

gsutil cp <folder-path>/data_prepro_pyspark_optimal_gcloud.py gs://<bucket-name>/scripts/

gsutil cp <folder-path>/model.py gs://<bucket-name>/scripts/
```

#### Running PySpark jobs

Preprocessing

```Google Cloud SDK Shell
gcloud dataproc jobs submit pyspark gs://<bucket-name>/scripts/dataprepro_pyspark_optimal_gcloud.py --cluster=<cluster-name> --region=<region> --properties=spark.executor.memory=4g,spark.driver.memory=4g,spark.executor.cores=2,spark.sql.shuffle.partitions=400,spark.default.parallelism=400,spark.sql.execution.arrow.pyspark.enabled=true -- --input-path=gs://<bucket-name>/input/ --output-path=gs://<bucket-name>/data-preprocessed/
```

Modelling

```
gcloud dataproc jobs submit pyspark gs://<bucket-name>/scripts/model.py --cluster=<cluster-name> --region=<region> -- --data-dir=gs://<bucket-name>/data-preprocessed --output-dir=gs://<bucket-name>/model_outputs --feature-names-json=gs://<bucket-name>/output/feature_names.json/part-00000*
```

#### Notes on Cloud Performance

Due to free-tier CPU quotas, job runtime was not efficient. With a paid account or increased quotas, Dataproc can scale to more workers and higher core counts, enabling faster distributed processing and training.
