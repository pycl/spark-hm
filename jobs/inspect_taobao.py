from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("inspect-taobao-mm").getOrCreate()

base = "hdfs://namenode:9000/data/taobao-mm/raw"

paths = {
    "train_samples": f"{base}/train_samples.parquet",
    "train_user_features": f"{base}/train_user_features.parquet",
    "item_features": f"{base}/item_features.parquet",
}

for name, path in paths.items():
    print("\n" + "=" * 80)
    print("TABLE:", name)
    print("PATH:", path)

    df = spark.read.parquet(path)

    print("\nCOLUMNS:")
    print(df.columns)

    print("\nSCHEMA:")
    df.printSchema()

    print("\nSAMPLE ROWS:")
    cols_to_show = df.columns[:8]

    df.select(*cols_to_show).show(5, truncate=80)

spark.stop()