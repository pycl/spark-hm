#1. 读取 HDFS 上的三个 raw 表
#2. 从 train_samples 提取 user_id、item_id、clicked
#3. 从 train_user_features 提取用户基础特征、历史序列长度、前 20 个历史 item/category
#4. 从 item_features 提取商品特征
#5. join 成推荐模型训练样本表
#6. 写入 HDFS
#7. 基于新训练样本表做 CTR 聚合统计
#8. 打印运行时间

import argparse
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["sample", "full"],
        default="sample",
        help="sample for debug, full for final experiment",
    )

    parser.add_argument(
        "--user_fraction",
        type=float,
        default=1,
        help="User sampling fraction used only in sample mode",
    )

    parser.add_argument(
        "--history_k",
        type=int,
        default=20,
        help="Number of historical item/category ids to keep",
    )

    parser.add_argument(
    "--history_mode",
    choices=["none", "length", "slice"],
    default="none",
    help="How to process user history sequences",
    )

    parser.add_argument(
        "--shuffle_partitions",
        type=int,
        default=128,
        help="spark.sql.shuffle.partitions",
    )

    parser.add_argument(
        "--output_partitions",
        type=int,
        default=128,
        help="Number of output partitions for joined training samples",
    )

    parser.add_argument(
        "--input_base",
        default="hdfs://namenode:9000/data/taobao-mm/raw",
        help="HDFS path to raw TAOBAO-MM tables",
    )

    parser.add_argument(
        "--output_base",
        default="hdfs://namenode:9000/data/taobao-mm/output",
        help="HDFS output base path",
    )

    return parser.parse_args()


def ctr_agg(df, group_cols):
    return (
        df.groupBy(*group_cols)
        .agg(
            F.count(F.lit(1)).alias("impressions"),
            F.sum(F.col("clicked")).alias("clicks"),
            F.avg(F.col("clicked").cast("double")).alias("ctr"),
        )
        .orderBy(F.desc("impressions"))
    )


def main():
    args = parse_args()

    spark = (
        SparkSession.builder
        .appName(f"taobao-mm-training-sample-{args.mode}")
        .config("spark.sql.shuffle.partitions", str(args.shuffle_partitions))
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    print("=" * 80)
    print("MODE:", args.mode)
    print("USER_FRACTION:", args.user_fraction)
    print("HISTORY_K:", args.history_k)
    print("SHUFFLE_PARTITIONS:", args.shuffle_partitions)
    print("OUTPUT_PARTITIONS:", args.output_partitions)
    print("SPARK MASTER:", spark.sparkContext.master)
    print("=" * 80)

    t0 = time.time()

    raw = args.input_base.rstrip("/")
    out = args.output_base.rstrip("/")

    samples_path = f"{raw}/train_samples.parquet"
    users_path = f"{raw}/train_user_features.parquet"
    items_path = f"{raw}/item_features.parquet"

    training_out = f"{out}/{args.mode}_training_samples"
    agg_category_out = f"{out}/{args.mode}_agg_item_category"
    agg_gender_out = f"{out}/{args.mode}_agg_user_gender"
    agg_age_out = f"{out}/{args.mode}_agg_user_age"
    agg_hist_out = f"{out}/{args.mode}_agg_hist_len_bucket"

    # ------------------------------------------------------------------
    # 1. Read and transform user features
    # ------------------------------------------------------------------
    t_users = time.time()

    if args.history_mode == "none":
        users = (
            spark.read.parquet(users_path)
            .select(
                F.col("129_1").alias("user_id"),
                F.col("130_1").alias("user_age"),
                F.col("130_2").alias("user_gender"),
                F.col("130_3").alias("user_province"),
                F.col("130_4").alias("user_city"),
                F.col("130_5").alias("user_city_level"),
            )
            .withColumn("hist_item_len", F.lit(None).cast("int"))
            .withColumn("hist_cat_len", F.lit(None).cast("int"))
        )

    elif args.history_mode == "length":
        users = (
            spark.read.parquet(users_path)
            .select(
                F.col("129_1").alias("user_id"),
                F.col("130_1").alias("user_age"),
                F.col("130_2").alias("user_gender"),
                F.col("130_3").alias("user_province"),
                F.col("130_4").alias("user_city"),
                F.col("130_5").alias("user_city_level"),
                F.col("150_2_180").alias("hist_item_ids"),
                F.col("151_2_180").alias("hist_cat_ids"),
            )
            .withColumn("hist_item_len", F.size(F.col("hist_item_ids")))
            .withColumn("hist_cat_len", F.size(F.col("hist_cat_ids")))
            .drop("hist_item_ids", "hist_cat_ids")
        )

    else:
        users = (
            spark.read.parquet(users_path)
            .select(
                F.col("129_1").alias("user_id"),
                F.col("130_1").alias("user_age"),
                F.col("130_2").alias("user_gender"),
                F.col("130_3").alias("user_province"),
                F.col("130_4").alias("user_city"),
                F.col("130_5").alias("user_city_level"),
                F.col("150_2_180").alias("hist_item_ids"),
                F.col("151_2_180").alias("hist_cat_ids"),
            )
            .withColumn("hist_item_len", F.size(F.col("hist_item_ids")))
            .withColumn("hist_cat_len", F.size(F.col("hist_cat_ids")))
            .withColumn("hist_item_ids_k", F.slice(F.col("hist_item_ids"), 1, args.history_k))
            .withColumn("hist_cat_ids_k", F.slice(F.col("hist_cat_ids"), 1, args.history_k))
            .drop("hist_item_ids", "hist_cat_ids")
        )

    if args.mode == "sample":
        # Deterministic user-level sampling.
        # This keeps complete sample rows for selected users.
        threshold = int(args.user_fraction * 1_000_000)
        users = users.where(
            F.pmod(F.abs(F.xxhash64(F.col("user_id"))), F.lit(1_000_000)) < F.lit(threshold)
        )

    print("USER_FEATURES_PREP_SECONDS:", time.time() - t_users)

    # ------------------------------------------------------------------
    # 2. Read samples
    # label_0: [1,0] means non-click, [0,1] means click
    # clicked = label_0[1]
    # ------------------------------------------------------------------
    t_samples = time.time()

    samples = (
        spark.read.parquet(samples_path)
        .select(
            F.col("129_1").alias("user_id"),
            F.col("205").alias("item_id"),
            F.col("label_0").getItem(1).cast("int").alias("clicked"),
        )
    )

    print("SAMPLES_PREP_SECONDS:", time.time() - t_samples)

    # ------------------------------------------------------------------
    # 3. Read item features
    # ------------------------------------------------------------------
    t_items = time.time()

    items = (
        spark.read.parquet(items_path)
        .select(
            F.col("205").alias("item_id"),
            F.col("206").alias("item_category"),
            F.col("213").alias("item_city"),
            F.col("214").alias("item_province"),
        )
    )

    print("ITEM_FEATURES_PREP_SECONDS:", time.time() - t_items)

    # ------------------------------------------------------------------
    # 4. Join into recommendation training samples
    # ------------------------------------------------------------------
    t_join = time.time()

    joined = (
        samples
        .join(users, on="user_id", how="inner" if args.mode == "sample" else "left")
        .join(items, on="item_id", how="left")
        .withColumn(
            "hist_item_len_bucket",
            F.when(F.col("hist_item_len").isNull(), F.lit("unknown"))
            .when(F.col("hist_item_len") <= 10, F.lit("000_010"))
            .when(F.col("hist_item_len") <= 50, F.lit("011_050"))
            .when(F.col("hist_item_len") <= 100, F.lit("051_100"))
            .when(F.col("hist_item_len") <= 500, F.lit("101_500"))
            .otherwise(F.lit("501_plus"))
        )
        .select(
            *[
                "user_id",
                "item_id",
                "clicked",
                "user_age",
                "user_gender",
                "user_province",
                "user_city",
                "user_city_level",
                "item_category",
                "item_city",
                "item_province",
                "hist_item_len",
                "hist_cat_len",
                "hist_item_len_bucket",
            ],
            *(
                ["hist_item_ids_k", "hist_cat_ids_k"]
                if args.history_mode == "slice"
                else []
            )
        )
    )

    print("JOIN_PLAN_CREATED_SECONDS:", time.time() - t_join)

    # ------------------------------------------------------------------
    # 5. Write joined training samples to HDFS
    # ------------------------------------------------------------------
    t_write = time.time()

    (
        joined
        .repartition(args.output_partitions, "clicked")
        .write
        .mode("overwrite")
        .parquet(training_out)
    )

    print("WRITE_TRAINING_SAMPLES_SECONDS:", time.time() - t_write)
    print("TRAINING_OUTPUT:", training_out)

    # ------------------------------------------------------------------
    # 6. Read the generated training samples and compute CTR aggregations
    # ------------------------------------------------------------------
    t_agg = time.time()

    train = spark.read.parquet(training_out)

    ctr_agg(train, ["item_category"]).write.mode("overwrite").parquet(agg_category_out)
    ctr_agg(train, ["user_gender"]).write.mode("overwrite").parquet(agg_gender_out)
    ctr_agg(train, ["user_age"]).write.mode("overwrite").parquet(agg_age_out)
    ctr_agg(train, ["hist_item_len_bucket"]).write.mode("overwrite").parquet(agg_hist_out)

    print("AGGREGATION_SECONDS:", time.time() - t_agg)
    print("AGG_CATEGORY_OUTPUT:", agg_category_out)
    print("AGG_GENDER_OUTPUT:", agg_gender_out)
    print("AGG_AGE_OUTPUT:", agg_age_out)
    print("AGG_HIST_OUTPUT:", agg_hist_out)

    print("=" * 80)
    print("TOTAL_TIME_SECONDS:", time.time() - t0)
    print("=" * 80)

    spark.stop()


if __name__ == "__main__":
    main()


