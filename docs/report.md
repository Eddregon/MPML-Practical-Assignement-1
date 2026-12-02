# Performance Evaluation of Parallel Logistic Regression in Spark

**Massively Parallel Machine Learning, Practical Assignment 1**

**Authors:** NIMHAOULIN Numidia, BARRIOS Edgar

Benchmark run on 1 December 2026.

## Introduction

We evaluate how the learning rate and L2 regularization affect training cost, then measure how Spark workers, partitions, and RDD caching affect end-to-end execution time and parallel speedup. The experiments and their saved outputs are in `experiments_simple.ipynb`.

## Experimental setup

The CSV `botnet_tot_syn_l.csv` contains 11 traffic features and a binary label per row.

| Setting | Value |
|---|---|
| Host | Apple M1 Pro, 10 physical cores (8 performance, 2 efficiency), 32 GB RAM |
| Runtime | Docker Desktop on macOS, ARM64 Linux container, 10 virtual CPUs, approximately 7.7 GiB of RAM |
| Software | PySpark 3.5.5, Java 11, NumPy 2.2.1 |
| Spark mode | `local[n]`, where `n` is the number of local worker threads |
| Spark driver memory | 4 GiB |
| Training | 10 gradient updates, NumPy seed 42 for each fit |
| Experiments 2–5 | Learning rate 1.5, L2 regularization coefficient 0, one timed run per configuration |

The timer covers reading and parsing the CSV, standardizing the features, training, and computing accuracy. It includes the first materialization of any cached RDD. Each run starts a new Spark context, with startup and shutdown outside the timed interval.

### Partitioning

For a target of `P` partitions, the notebook sets `spark.hadoop.mapreduce.input.fileinputformat.split.minsize` to about `file_size / P`, so that `textFile(path, P)` returns exactly `P` splits of roughly equal size. `getNumPartitions()` checks the count in every run. We avoided `coalesce`, which merges whole splits and produces unequal partitions, and `repartition`, which adds a shuffle whose output Spark can reuse across jobs. That reuse is an implicit form of persistence and would bias the uncached experiments.

### Implementation

`load_data` applies the same maps as `readFile` and calls `normalize`, keeping the intermediate RDDs so that Experiment 3 can cache after reading, parsing, or standardization. All transformations are narrow `map`s, so each action runs as a single stage of `P` tasks, without a shuffle.

Each pass of `train` computes the gradients and the loss in a single `map` and `reduce`. A timed run has **13 actions**: one for the feature means and standard deviations, eleven in `train` (ten gradient updates and a final cost evaluation), and one for accuracy. With learning rate 1.5, λ = 0, and ten updates, the model reaches **92.46% training accuracy** (`logistic_regression.ipynb`, measured on the training data).

## 1. Hyperparameter exploration

Both sweeps use four workers and four partitions. The notebook caches the normalized data and resets the random seed before each fit so that the curves start from the same initial weights and bias.

### 1a. Learning rate

![Training cost over ten updates for four learning rates at zero regularization](../results/simple/exp1a_learning_rate.png)

*Figure 1. Training cost for learning rates of 0.01, 0.1, 0.5, and 1.5.*

The first point shows the cost after the first update to the weights and bias. All four runs start with the same parameters and the same initial gradient. The learning rate changes the size of that first step, so the costs already differ at iteration 1.

The cost decreased after each observed update for all four rates. At 0.01 the steps were small and the cost changed little over ten updates. The curve at 1.5 fell fastest and reached 0.2205, the lowest final cost among the tested rates. Its improvement slowed toward the end, and the ten observed updates showed no oscillation.

| Learning rate | Cost after update 1 | Cost after update 10 |
|---:|---:|---:|
| 0.01 | 1.6219 | 1.5671 |
| 0.1 | 1.5667 | 1.1045 |
| 0.5 | 1.3319 | 0.3895 |
| 1.5 | 0.8442 | 0.2205 |

### 1b. L2 regularization

![Penalized training cost over ten updates for four L2 coefficients at learning rate 1.5](../results/simple/exp1b_regularization.png)

*Figure 2. Training cost for four L2 coefficients with the learning rate fixed at 1.5.*

| L2 coefficient λ | Cost after update 1 | Cost after update 10 |
|---:|---:|---:|
| 0 | 0.8442 | 0.2205 |
| 0.01 | 0.8443 | 0.2234 |
| 0.1 | 0.8445 | 0.2469 |
| 1 | 0.8240 | 0.3761 |

The plotted cost includes the L2 penalty `λ / (2k) · Σ w_i²` with `k = 11`, so λ = 0.01 has almost no effect and its curve overlaps λ = 0. Larger values raise the curve and make it flatten earlier (near 0.376 at λ = 1), partly because the penalty itself is added to the cost. Whether regularization improves generalization cannot be judged from the training cost; it would require held-out data. At λ = 1, the cost after the first update is slightly lower (0.8240 vs. 0.8442), probably because the extra gradient term `(λ / k) · w` shrinks the random initial weights toward zero.

## 2. Performance and speedup without caching

![Execution time and speedup with one to thirteen workers and an equal number of partitions](../results/simple/exp2_performance_speedup.png)

*Figure 3. Uncached execution time and speedup as workers and partitions increase together.*

The sweep uses the same number of workers and partitions, from 1 to 13. Speedup is `S(n) = T(1) / T(n)`, and parallel efficiency is `E(n) = S(n) / n`.

| Workers = partitions | Time (s) | Speedup | Efficiency |
|---:|---:|---:|---:|
| 1 | 124.79 | 1.00× | 1.00 |
| 2 | 66.18 | 1.89× | 0.94 |
| 3 | 44.48 | 2.81× | 0.94 |
| 4 | 33.37 | 3.74× | 0.93 |
| 5 | 28.20 | 4.43× | 0.89 |
| 6 | 23.95 | 5.21× | 0.87 |
| 7 | 21.33 | 5.85× | 0.84 |
| 8 | 20.00 | 6.24× | 0.78 |
| **9** | **19.84** | **6.29×** | **0.70** |
| 10 | 24.13 | 5.17× | 0.52 |
| 11 | 23.54 | 5.30× | 0.48 |
| 12 | 21.59 | 5.78× | 0.48 |
| 13 | 20.76 | 6.01× | 0.46 |

Efficiency stays at 0.93–0.94 up to four workers, then falls as the curve flattens around eight. The 0.15 s gap between eight and nine workers is much smaller than the run-to-run variation (see *Limits of the measurements*), so the two are equivalent; nine was selected because it gave the minimum observed time.

We see three plausible causes for the shape of the curve:

1. **Plateau at 8–9 workers.** The M1 Pro has eight performance cores. Additional tasks run on the slower efficiency cores or share a core, and since a stage ends with its slowest task, they delay the whole stage.
2. **Peak at ten workers.** Each PySpark task uses a JVM thread plus a Python worker process, and the driver, macOS, and the Docker VM also need CPU time. With ten tasks on ten vCPUs, no CPU is left for them.
3. **Partial recovery at 11–13 workers.** With more threads than vCPUs, tasks are smaller and the OS time-slices them, which can even out the load (24.13 s at ten workers, 20.76 s at thirteen).

## 3. Impact of caching

### 3a. Computation DAG

![Dependency graph from the CSV through parsing, normalization, gradient descent, and accuracy, with the three candidate cache locations](../results/simple/exp3a_dag.png)

*Figure 4. Dependencies for the full timed pipeline. The blue nodes are the candidate cache locations.*

Without caching, each action recomputes its lineage from `textFile`, so the CSV is read and parsed 13 times. The arrows from μ, σ and from w, b are driver values sent to the tasks in closures, not RDD dependencies. When the normalized RDD is cached, the first training pass fills the cache, and the later passes and the accuracy reuse it.

### 3b. Cache placement at nine workers and nine partitions

![Execution times for five cache strategies, with the normalized RDD cache as the fastest strategy](../results/simple/exp3b_cache_strategies.png)

*Figure 5. End-to-end time for five cache strategies at the best configuration observed in Experiment 2.*

| Strategy | Cache calls | Time (s) | Time saved vs. no cache |
|---|---:|---:|---:|
| None | 0 | 22.92 | 0.0% |
| Raw text lines | 1 | 20.90 | 8.8% |
| Parsed `(X, y)` records | 1 | 13.48 | 41.2% |
| **Normalized RDD** | **1** | **12.24** | **46.6%** |
| Parsed records and normalized RDD | 2 | 12.60 | 45.0% |

From the DAG, each strategy executes the following number of full passes over the data:

| Strategy | CSV reads | Parsing passes | Standardization passes |
|---|---:|---:|---:|
| None | 13 | 13 | 12 |
| Raw text lines | 1 | 13 | 12 |
| Parsed records | 1 | 1 | 12 |
| Normalized RDD | 2 | 2 | 1 |
| Parsed records and normalized RDD | 1 | 1 | 1 |

Caching the raw lines saves only 8.8%, so reading the file is cheap. Caching the parsed records saves 41.2% even though twelve standardization passes remain: parsing the text into NumPy arrays is the main avoidable cost. Caching the normalized RDD also removes the standardization passes, with a single `cache()` call. Parsed and normalized are the only RDDs reused by more than one action, so caching both is the strategy suggested by the DAG; we test it to check whether the second `cache()` call pays off. It saves one extra parse but has to fill a second cache; the 0.36 s difference is within run-to-run variation, so the single cache is the best strategy with the fewest calls. The remaining ~12 s is mostly training itself: each pass still deserializes the cached Python records and computes the gradients row by row.

### 3c. Cached and uncached scaling

![Side-by-side comparison of time and speedup for the uncached and normalized-cache sweeps](../results/simple/exp3c_cache_vs_no_cache.png)

*Figure 6. The uncached curve from Experiment 2 and a second sweep with the normalized RDD cached.*

| Workers = partitions | Uncached (s) | Cached (s) | Uncached speedup | Cached speedup | Time saved |
|---:|---:|---:|---:|---:|---:|
| 1 | 124.79 | 82.92 | 1.00× | 1.00× | 33.5% |
| 2 | 66.18 | 44.64 | 1.89× | 1.86× | 32.5% |
| 3 | 44.48 | 29.71 | 2.81× | 2.79× | 33.2% |
| 4 | 33.37 | 21.95 | 3.74× | 3.78× | 34.2% |
| 5 | 28.20 | 18.11 | 4.43× | 4.58× | 35.8% |
| 6 | 23.95 | 15.79 | 5.21× | 5.25× | 34.1% |
| 7 | 21.33 | 13.51 | 5.85× | 6.14× | 36.7% |
| 8 | 20.00 | 12.64 | 6.24× | 6.56× | 36.8% |
| **9** | **19.84** | **12.40** | **6.29×** | **6.69×** | **37.5%** |
| 10 | 24.13 | 12.51 | 5.17× | 6.63× | 48.1% |
| 11 | 23.54 | 13.88 | 5.30× | 5.97× | 41.0% |
| 12 | 21.59 | 13.81 | 5.78× | 6.01× | 36.1% |
| 13 | 20.76 | 13.09 | 6.01× | 6.33× | 36.9% |

The cache saves about a third of the time at almost every worker count. The work it removes (reading, parsing, standardizing) is spread over the same partitions as the rest of the computation, so it parallelizes equally well, and the two speedup curves have a similar shape.

- **1–3 workers.** Caching saves a nearly constant ~33% of the time (32.5–33.5%). The avoided work (re-reading, re-parsing, and re-standardizing the data at every action) is parallel like the rest of the computation, so the saving in seconds shrinks as 1/n (41.9 s, 21.5 s, 14.8 s) while the uncached/cached time ratio stays ≈ 1.5. The two speedup curves are therefore almost identical.
- **4–9 workers.** Both curves keep rising. The cached runs are slightly more efficient at every point, with savings of 34.1–37.5%.
- **10–13 workers.** Neither curve improves beyond nine workers. The uncached jump at ten workers (19.84 → 24.13 s) does not appear with the cache (12.40 → 12.51 s), so it is probably partly noise, which inflates the savings at ten and eleven workers (48.1% and 41.0%).

## 4. Effect of partitions with four workers

![Execution time with four workers and one to eight partitions, with the minimum at four partitions](../results/simple/exp4_partitions.png)

*Figure 7. Uncached execution time as the number of partitions changes with four workers.*

Each partition is processed by one task, and four workers can run at most four tasks at the same time. Since the partitions have equal size, the tasks of a stage take about the same time.

- **1 to 4 partitions.** Each additional partition puts one more worker to use, and each task processes a smaller share of the data. The time drops from 122.37 s with one partition to 33.19 s with four, where all four workers are busy.
- **5 partitions.** The time jumps to 53.07 s. The first four tasks run together, but the fifth must wait for a free worker and then runs alone while the other three sit idle, so each stage takes two rounds of tasks instead of one. With four partitions, a stage lasts as long as one task processing 1/4 of the data; with five, it lasts as long as two tasks of 1/5 each, i.e. 2/5 of the data. The expected ratio, (2/5) / (1/4) = 1.6, matches the measured one (53.07 s / 33.19 s = 1.60).
- **6 to 8 partitions.** More tasks fill the second round, and each task is smaller, so the time decreases again (45.62 s, 39.85 s, 35.44 s). With eight partitions both rounds are full and the time comes close to the four-partition minimum; the remaining gap reflects the overhead of scheduling twice as many tasks in each of the 13 stages.

Increasing the number of partitions therefore helps only while it gives work to idle workers. The best choice is a number of partitions equal to the number of workers, or a multiple of it, so that no worker sits idle in the last round.

## 5. Effect of workers with two partitions

![Execution time with two partitions and one to thirteen workers, with a steep drop from one to two workers and a plateau afterward](../results/simple/exp5_workers.png)

*Figure 8. Uncached execution time as the number of workers changes with two partitions.*

The time fell from 120.31 s at one worker to 63.27 s at two (1.90×), then stayed between 61.48 and 64.34 s, about half the one-worker time. With two partitions, each stage has only two tasks: one worker runs them one after the other, two workers run them together, and any additional worker has nothing to do. The remaining differences (at most 2.8% below the two-worker time) are within run-to-run variation.

## Limits of the measurements

Each configuration was timed once per experiment. Four configurations were measured in two different experiments, which gives an estimate of run-to-run variation:

| Configuration | First timing | Second timing | Gap (vs. shorter time) |
|---|---:|---:|---:|
| 4 workers, 4 partitions, uncached | Exp. 2, 33.37 s | Exp. 4, 33.19 s | 0.5% |
| 9 workers, 9 partitions, normalized cache | Exp. 3b, 12.24 s | Exp. 3c, 12.40 s | 1.3% |
| 2 workers, 2 partitions, uncached | Exp. 2, 66.18 s | Exp. 5, 63.27 s | 4.6% |
| 9 workers, 9 partitions, uncached | Exp. 2, 19.84 s | Exp. 3b, 22.92 s | 15.5% |

Three gaps are below 5%; the largest (15.5%) is at nine workers, close to Docker’s ten-vCPU limit. Differences smaller than this, such as eight vs. nine workers, should not be over-interpreted.

## Conclusion

Nine workers and nine partitions gave the lowest observed time in both sweeps. Eight workers reached nearly the same uncached time. Caching the normalized RDD once was the fastest strategy in the cache placement test. At nine workers, it cut the time in the scaling sweep from 19.84 s to 12.40 s. The timings point to repeated CSV parsing as the main avoidable cost, with file reads contributing much less. This explains why caching the normalized RDD, whose records are already parsed and standardized, saved the most time with a single `cache()` call.

For this pipeline, choose enough partitions to keep the workers busy, and start with a multiple of the worker count when the partitions are balanced. Four partitions worked best with four workers in this run. With two partitions, two workers captured nearly all the speedup. Beyond the plateau at 8–9 workers, adding workers yielded no further speedup on this 10-vCPU container.
