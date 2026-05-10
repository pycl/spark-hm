from pyspark.sql import SparkSession
import sys
import os
import socket

spark = SparkSession.builder.appName("check-conda-pack").getOrCreate()

print("=" * 80)
print("DRIVER_HOST:", socket.gethostname())
print("DRIVER_PYTHON:", sys.executable)
print("SPARK_MASTER:", spark.sparkContext.master)
print("=" * 80)

def check_executor_env(x):
    import sys
    import os
    import socket
    import pandas
    import numpy
    import pyarrow

    return {
        "executor_host": socket.gethostname(),
        "executor_python": sys.executable,
        "executor_python_realpath": os.path.realpath(sys.executable),
        "conda_python_exists": os.path.exists("./taobao_env/bin/python"),
        "pandas_version": pandas.__version__,
        "numpy_version": numpy.__version__,
        "pyarrow_version": pyarrow.__version__,
        "current_workdir": os.getcwd(),
    }

rows = spark.sparkContext.parallelize([1], 1).map(check_executor_env).collect()

print("EXECUTOR_ENV_RESULT:")
for row in rows:
    print(row)

spark.stop()