#导入 PySpark 和计时模块。SparkSession 是 Spark SQL/DataFrame 的入口。
from pyspark.sql import SparkSession
from pyspark.sql.functions import col
import time
#创建 Spark 应用，名字叫 test-hdfs-yarn
spark = SparkSession.builder.appName('test-hdfs-yarn').getOrCreate()
#这个很重要，可以确认到底是在本地跑，还是通过 YARN 跑。
print("SPARK MASTER:",spark.sparkContext.master)

t0 = time.time()

#生成一个 DataFrame，里面有 500 万行，只有一列 id：从0到 4999999。
#然后添加一列 group_id，是 id 除以 10 的余数。最后按照 group_id 分组，统计每个组的行数。
df = spark.range(0,5_000_000)
#也就是说数据会被分成 10 组
df = df.withColumn("group_id", col("id")%10)
#按 group_id 分组计数，理论结果应该是每个组大约 500,000 行
result = df.groupBy("group_id").count()

output_path = "hdfs://namenode:9000/data/output/test_hdfs_yarn"

#把结果写入 HDFS，格式是 Parquet。
result.write.mode("overwrite").parquet(output_path)
#再从 HDFS 把刚刚写出的结果读回来，并打印出来看看。最后统计一下行数和耗时。
check = spark.read.parquet(output_path)
check.show()

print("ROWS:", check.count())
print("TIME_SECONDS:", time.time() - t0)
#关闭 Spark 应用。
spark.stop()