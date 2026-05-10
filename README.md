# Spark Homework

Local Docker-based big-data environment for running a Spark assignment in two modes:

- `--master local[*]`
- `--master yarn`

The project runs Hadoop HDFS, YARN, Spark, Hive, and Zeppelin in Docker. The experiment uses the TAOBAO-MM dataset, builds a recommendation training table from raw Parquet tables, writes the result to HDFS, and computes several CTR aggregations.

## Stack

- Docker Compose
- Hadoop HDFS
- YARN ResourceManager / NodeManager
- Spark 3.5.6 with PySpark
- Hive Metastore + HiveServer2
- Zeppelin 0.11.2
- `conda-pack` for shipping the Python environment to YARN executors

## Project Layout

```text
conf/                         Hadoop/YARN/HDFS config files
jobs/check_conda_pack.py      Verifies Python packages on YARN executors
jobs/inspect_taobao.py        Prints schemas and sample rows from raw HDFS tables
jobs/process_taobao_mm.py     Main Spark processing job
jobs/test_hdfs_yarn.py        Small Spark/HDFS/YARN connectivity test
notebooks/                    Zeppelin notebooks
screenshots/                  Result screenshots
docker-compose.yml            Local cluster definition
hadoop.env                    Hadoop/YARN container settings
hive.env                      Hive metastore settings
```


## Services

Start the environment:

```bash
docker compose up -d
```

Useful UIs:

```text
HDFS NameNode:        http://localhost:9870
YARN ResourceManager: http://localhost:8088
YARN NodeManager:     http://localhost:8042
Hadoop HistoryServer: http://localhost:8188
Zeppelin:             http://localhost:8080
Spark UI:             http://localhost:4040
HiveServer2:          localhost:10000
Hive Metastore:       localhost:9083
```

Stop the environment:

```bash
docker compose down
```

## Local Paths To Check

`docker-compose.yml` mounts the TAOBAO-MM raw dataset into the `namenode` container. Before running on another machine, update this host path:

```yaml
E:/master_sem_1/3 SEM/rank_dmt/CVAR-main/TaoBao-MM/raw:/mnt/taobao-mm/raw:ro
```

The Zeppelin container also expects a Spark distribution at:

```text
spark-dist/spark
```

This directory is ignored because it is large and can be recreated from a Spark release archive.

## Upload Data To HDFS

Create HDFS directories:

```bash
docker exec -it namenode hdfs dfs -mkdir -p /data/taobao-mm/raw
docker exec -it namenode hdfs dfs -mkdir -p /envs
```

Upload the TAOBAO-MM raw Parquet tables:

```bash
docker exec -it namenode hdfs dfs -put -f /mnt/taobao-mm/raw/train_samples.parquet /data/taobao-mm/raw/
docker exec -it namenode hdfs dfs -put -f /mnt/taobao-mm/raw/train_user_features.parquet /data/taobao-mm/raw/
docker exec -it namenode hdfs dfs -put -f /mnt/taobao-mm/raw/item_features.parquet /data/taobao-mm/raw/
```

Check the uploaded files:

```bash
docker exec -it namenode hdfs dfs -ls -h /data/taobao-mm/raw
```

## Basic Checks

Run a small Spark/HDFS test:

```bash
docker exec -it spark-client spark-submit \
  --master yarn \
  /opt/jobs/test_hdfs_yarn.py
```

Inspect TAOBAO-MM schemas:

```bash
docker exec -it spark-client spark-submit \
  --master yarn \
  /opt/jobs/inspect_taobao.py
```

## Main Job

The main job reads:

```text
hdfs://namenode:9000/data/taobao-mm/raw/train_samples.parquet
hdfs://namenode:9000/data/taobao-mm/raw/train_user_features.parquet
hdfs://namenode:9000/data/taobao-mm/raw/item_features.parquet
```

It writes:

```text
hdfs://namenode:9000/data/taobao-mm/output/full_training_samples
hdfs://namenode:9000/data/taobao-mm/output/full_agg_item_category
hdfs://namenode:9000/data/taobao-mm/output/full_agg_user_gender
hdfs://namenode:9000/data/taobao-mm/output/full_agg_user_age
hdfs://namenode:9000/data/taobao-mm/output/full_agg_hist_len_bucket
```

### Local Mode

```bash
docker exec -it spark-client spark-submit \
  --master "local[*]" \
  /opt/jobs/process_taobao_mm.py \
  --mode full \
  --history_mode none \
  --shuffle_partitions 128 \
  --output_partitions 128 \
  --output_base hdfs://namenode:9000/data/taobao-mm/output
```

### YARN Mode

```bash
docker exec -it spark-client spark-submit \
  --master yarn \
  --deploy-mode client \
  --num-executors 2 \
  --executor-cores 2 \
  --executor-memory 2g \
  --driver-memory 2g \
  /opt/jobs/process_taobao_mm.py \
  --mode full \
  --history_mode none \
  --shuffle_partitions 128 \
  --output_partitions 128 \
  --output_base hdfs://namenode:9000/data/taobao-mm/output
```

## Conda-Pack On YARN

Upload the packed environment to HDFS:

```bash
docker exec -it namenode hdfs dfs -put -f /workspace/taobao_env_py38.tar.gz /envs/
```

Verify that YARN executors use the packed environment:

```bash
docker exec -it spark-client spark-submit \
  --master yarn \
  --deploy-mode client \
  --archives hdfs://namenode:9000/envs/taobao_env_py38.tar.gz#taobao_env \
  --conf spark.yarn.appMasterEnv.PYSPARK_PYTHON=./taobao_env/bin/python \
  --conf spark.executorEnv.PYSPARK_PYTHON=./taobao_env/bin/python \
  /opt/jobs/check_conda_pack.py
```

Run the full job with `conda-pack`:

```bash
docker exec -it spark-client spark-submit \
  --master yarn \
  --deploy-mode client \
  --num-executors 2 \
  --executor-cores 2 \
  --executor-memory 2g \
  --driver-memory 2g \
  --archives hdfs://namenode:9000/envs/taobao_env_py38.tar.gz#taobao_env \
  --conf spark.yarn.appMasterEnv.PYSPARK_PYTHON=./taobao_env/bin/python \
  --conf spark.executorEnv.PYSPARK_PYTHON=./taobao_env/bin/python \
  /opt/jobs/process_taobao_mm.py \
  --mode full \
  --history_mode none \
  --shuffle_partitions 128 \
  --output_partitions 128 \
  --output_base hdfs://namenode:9000/data/taobao-mm/output_conda
```

## Experiment Results

The full dataset was processed in all required modes. The screenshots are stored in `screenshots/`.

| Mode | Spark master | Output base | Total time |
| --- | --- | --- | ---: |
| Local | `local[*]` | `/data/taobao-mm/output` | 81.66 s |
| YARN | `yarn` | `/data/taobao-mm/output` | 82.87 s |
| YARN + conda-pack | `yarn` | `/data/taobao-mm/output_conda` | 87.37 s |

For the YARN + conda-pack run, `check_conda_pack.py` confirmed that the executor used the unpacked environment and loaded:

```text
pandas 2.0.3
numpy 1.24.4
pyarrow 17.0.0
```

## Notes

- HDFS replication is set to `1` because this is a local Docker cluster.
- YARN resources are configured in `hadoop.env`: 8192 MB memory and 4 vcores for the NodeManager.
- The main workload scans the complete raw dataset, joins user/item/sample tables, writes a full training table, then computes CTR aggregations.
- If Spark fails in local mode with `Java heap space`, increase Docker/WSL memory or reduce `--shuffle_partitions` and executor memory pressure.
