# Pandas vs PySpark benchmark (generated)

## Environment

- **cpu**: Intel(R) Xeon(R) Processor @ 2.10GHz
- **logical_cores**: 4
- **ram_gb**: 15.7
- **os**: Linux-6.18.44-fc-v3140-x86_64-with-glibc2.39
- **python**: 3.12.3
- **java**: openjdk version "21.0.13.1" 2026-11-17
- **spark_master**: local[*]
- **spark_driver_memory**: 8g
- **spark_shuffle_partitions**: 16 (64 for the synthetic_x32 Spark run; see runs[].spark_shuffle_partitions)
- **pandas**: 2.2.3
- **numpy**: 2.2.6
- **pyarrow**: 26.0.1
- **pyspark**: 4.0.1

## Total time and peak memory (median of runs)

| dataset | rows | synthetic | engine | runs | total s (min-max) | Spark startup s | peak memory MB (RssAnon) |
|---|---:|---|---|---:|---:|---:|---:|
| real_0.1 | 145,864 | no | pandas | 3 | 1.39 (1.38-1.41) |  | 284 |
| real_0.1 | 145,864 | no | spark | 3 | 16.54 (16.48-17.80) | 5.1 | 1911 |
| real_0.25 | 364,661 | no | pandas | 3 | 3.31 (3.23-3.37) |  | 466 |
| real_0.25 | 364,661 | no | spark | 3 | 21.41 (20.81-22.57) | 4.9 | 2184 |
| real_0.5 | 729,322 | no | pandas | 3 | 6.07 (6.03-6.81) |  | 780 |
| real_0.5 | 729,322 | no | spark | 3 | 25.70 (24.84-26.11) | 4.9 | 2308 |
| real_1.0 | 1,458,644 | no | pandas | 3 | 12.83 (12.77-13.23) |  | 1375 |
| real_1.0 | 1,458,644 | no | spark | 3 | 34.91 (34.46-34.98) | 4.6 | 3221 |
| synthetic_x2 | 2,917,288 | yes | pandas | 1 | 25.91 (25.91-25.91) |  | 2646 |
| synthetic_x2 | 2,917,288 | yes | spark | 1 | 51.04 (51.04-51.04) | 5.1 | 4766 |
| synthetic_x4 | 5,834,576 | yes | pandas | 1 | 59.15 (59.15-59.15) |  | 5174 |
| synthetic_x4 | 5,834,576 | yes | spark | 1 | 81.34 (81.34-81.34) | 5.4 | 6989 |
| synthetic_x8 | 11,669,152 | yes | pandas | 1 | 120.14 (120.14-120.14) |  | 10421 |
| synthetic_x8 | 11,669,152 | yes | spark | 1 | 122.59 (122.59-122.59) | 5.5 | 8967 |
| synthetic_x16 | 23,338,304 | yes | spark | 1 | 244.42 (244.42-244.42) | 5.7 | 9015 |
| synthetic_x32 | 46,676,608 | yes | spark (64 shuffle partitions) | 1 | 488.53 (488.53-488.53) | 5.4 | 8915 |

## Stage times in seconds (median)

| dataset | engine | load | clean | features | window | aggregate | write |
|---|---|---:|---:|---:|---:|---:|---:|
| real_0.1 | pandas | 0.33 | 0.16 | 0.50 | 0.09 | 0.07 | 0.24 |
| real_0.1 | spark | 4.47 | 2.40 | 3.14 | 2.34 | 2.12 | 2.20 |
| real_0.25 | pandas | 0.79 | 0.47 | 1.24 | 0.22 | 0.14 | 0.41 |
| real_0.25 | spark | 5.14 | 3.17 | 4.25 | 3.86 | 2.43 | 2.64 |
| real_0.5 | pandas | 1.59 | 0.93 | 2.34 | 0.41 | 0.23 | 0.64 |
| real_0.5 | spark | 5.53 | 3.94 | 5.42 | 4.79 | 2.65 | 3.22 |
| real_1.0 | pandas | 3.10 | 2.23 | 4.91 | 0.90 | 0.47 | 1.31 |
| real_1.0 | spark | 6.92 | 5.45 | 8.21 | 7.11 | 2.83 | 4.13 |
| synthetic_x2 | pandas | 6.09 | 4.48 | 9.67 | 2.05 | 1.08 | 2.53 |
| synthetic_x2 | spark | 9.53 | 7.67 | 12.01 | 11.97 | 4.07 | 5.79 |
| synthetic_x4 | pandas | 14.16 | 10.23 | 22.26 | 4.39 | 2.52 | 5.58 |
| synthetic_x4 | spark | 17.47 | 14.42 | 17.63 | 19.34 | 3.77 | 8.71 |
| synthetic_x8 | pandas | 29.39 | 20.71 | 47.15 | 8.86 | 4.33 | 9.69 |
| synthetic_x8 | spark | 23.96 | 20.80 | 25.31 | 34.69 | 4.45 | 13.39 |
| synthetic_x16 | spark | 44.84 | 40.12 | 47.24 | 80.29 | 7.06 | 24.88 |
| synthetic_x32 | spark (64 shuffle partitions) | 92.21 | 80.43 | 87.26 | 157.64 | 25.48 | 45.52 |

## Speed ratio (Pandas total / Spark total; >1 means Spark faster)

| dataset | rows | ratio |
|---|---:|---:|
| real_0.1 | 145,864 | 0.08 |
| real_0.25 | 364,661 | 0.15 |
| real_0.5 | 729,322 | 0.24 |
| real_1.0 | 1,458,644 | 0.37 |
| synthetic_x2 | 2,917,288 | 0.51 |
| synthetic_x4 | 5,834,576 | 0.73 |
| synthetic_x8 | 11,669,152 | 0.98 |

## Runs that did not finish

| dataset | engine | rows | status |
|---|---|---:|---|
| synthetic_x16 | pandas | 23,338,304 | MemoryError |
| synthetic_x32 | pandas | 46,676,608 | MemoryError |
| synthetic_x32 | spark | 46,676,608 | SparkOutOfMemory |
