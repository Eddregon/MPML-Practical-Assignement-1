# Performance Evaluation of Parallel Logistic Regression in Spark

**Massively Parallel Machine Learning, Practical Assignment 1**

Benchmark run on 1 December 2026.

## Experimental setup

The experiments use the 1,000,000 labeled rows in `botnet_tot_syn_l.csv`. Each row contains 11 traffic features and a binary label. The pipeline reads the CSV, converts each row to a feature vector and label, standardizes the features, trains the logistic regression model, and computes accuracy on the processed data.

| Setting | Value |
|---|---|
| Host | Apple M1 Pro, 10 physical cores (8 performance, 2 efficiency), 32 GB RAM |
| Runtime | Docker Desktop on macOS, ARM64 Linux container, 10 virtual CPUs, approximately 7.7 GiB of RAM |
| Software | PySpark 3.5.5, Java 11, NumPy 2.2.1 |
| Spark mode | `local[n]`, where `n` is the number of local worker threads |
| Spark driver memory | 4 GiB |
| Training | 10 gradient updates, NumPy seed 42 for each fit |
| Experiments 2–5 | Learning rate 1.5, L2 regularization coefficient 0, one timed run per configuration |

Each timed run starts a new Spark context. The timer starts before the notebook loads the CSV and stops after the accuracy calculation, so it includes the first materialization of any cached RDD. Spark context startup and shutdown fall outside the timed interval. The notebook verifies the partition count returned by `textFile` for every configuration.

The saved execution contains eight figures and 52 timings. [Executed notebook](experiments_simple.ipynb) · [Raw timings](results/simple/times.json)

## 1. Hyperparameter exploration

Both sweeps use four workers and four partitions. The notebook caches the normalized data and resets the random seed before each fit so that the curves start from the same initial weights and bias.

### 1a. Learning rate

![Training cost over ten updates for four learning rates at zero regularization](results/simple/exp1a_learning_rate.png)

*Figure 1. Training cost for learning rates of 0.01, 0.1, 0.5, and 1.5.*

The cost decreased after each observed update for all four rates. At 0.01 the steps were small and the cost changed little over ten updates. The curve at 1.5 fell fastest and reached 0.2205, the lowest final cost among the tested rates. Its improvement slowed toward the end, and the ten observed updates showed no oscillation.

| Learning rate | Cost after update 1 | Cost after update 10 |
|---:|---:|---:|
| 0.01 | 1.6219 | 1.5671 |
| 0.1 | 1.5667 | 1.1045 |
| 0.5 | 1.3319 | 0.3895 |
| 1.5 | 0.8442 | 0.2205 |

### 1b. L2 regularization

![Penalized training cost over ten updates for four L2 coefficients at learning rate 1.5](results/simple/exp1b_regularization.png)

*Figure 2. Training cost for four L2 coefficients with the learning rate fixed at 1.5.*

The curves for λ = 0 and λ = 0.01 remained close. At λ = 0.1, the final cost reached 0.2469. With the strongest penalty, λ = 1, the optimizer gives more weight to keeping the coefficients small, and the cost flattened near 0.376. Changing λ changes both the objective and the parameter updates. A comparison of generalization would require a common metric on held-out data.

| L2 coefficient λ | Cost after update 1 | Cost after update 10 |
|---:|---:|---:|
| 0 | 0.8442 | 0.2205 |
| 0.01 | 0.8443 | 0.2234 |
| 0.1 | 0.8445 | 0.2469 |
| 1 | 0.8240 | 0.3761 |

## 2. Performance and speedup without caching

![Execution time and speedup with one to thirteen workers and an equal number of partitions](results/simple/exp2_performance_speedup.png)

*Figure 3. Uncached execution time and speedup as workers and partitions increase together.*

The sweep uses the same number of workers and partitions, from 1 to 13. Speedup at worker count $n$ is $T(1)/T(n)$. The time fell from 124.79 s at one worker to 33.37 s at four, a 3.74× speedup. It reached 20.00 s at eight workers and a minimum of **19.84 s at nine workers and nine partitions**, for a speedup of **6.29×**.

The curve starts to flatten around eight to nine workers. The improvement from eight to nine was 0.15 s, less than 1%. At ten workers the time rose to 24.13 s, then declined to 20.76 s at thirteen. The extra local threads at 11–13 exceed Docker’s ten virtual CPUs. Task scheduling and contention for shared resources are plausible contributors to the loss of scaling. The timing data do not identify which physical core types executed the tasks or explain the individual peak at ten workers.

## 3. Impact of caching

### 3a. Computation DAG

![Dependency graph from the CSV through parsing, normalization, gradient descent, and accuracy, with the three candidate cache locations](results/simple/exp3a_dag.png)

*Figure 4. Dependencies for the full timed pipeline. The blue nodes are the candidate cache locations.*

The pipeline uses one action to compute the feature means and standard deviations, eleven actions in `train`, and one action for accuracy. The driver reuses the same normalization statistics for all eleven training passes. The first ten passes produce parameter updates, and the last evaluates the final cost.

Without a persisted RDD, Spark can recompute the upstream transformations when a new action requires their data. Caching the normalized RDD preserves the output of reading, parsing, and standardizing the rows for use by later training passes and the accuracy calculation. The first training pass fills that cache inside the timed interval. [Apache Spark RDD persistence guide](https://spark.apache.org/docs/3.5.6/rdd-programming-guide.html#rdd-persistence)

### 3b. Cache placement at nine workers and nine partitions

![Execution times for five cache strategies, with the normalized RDD cache as the fastest strategy](results/simple/exp3b_cache_strategies.png)

*Figure 5. End-to-end time for five cache strategies at the best configuration observed in Experiment 2.*

| Strategy | Cache calls | Time (s) | Time saved vs. the uncached control in this series |
|---|---:|---:|---:|
| None | 0 | 22.92 | 0.0% |
| Raw text lines | 1 | 20.90 | 8.8% |
| Parsed `(X, y)` records | 1 | 13.48 | 41.2% |
| **Normalized RDD** | **1** | **12.24** | **46.6%** |
| Parsed records and normalized RDD | 2 | 12.60 | 45.0% |

Caching raw text saves repeated source reads, while later passes still parse and standardize the rows. Caching parsed records also saves parsing. Caching the normalized RDD saves all three upstream steps on subsequent passes. It had the lowest measured time with a single cache call. The two-cache strategy was within 5% of that time and required a second cache call, so the notebook selected the normalized RDD alone.

The uncached control in this series was 22.92 s, 15.5% slower than the 19.84 s observed at the same configuration in Experiment 2.

### 3c. Cached and uncached scaling

![Side-by-side comparison of time and speedup for the uncached and normalized-cache sweeps](results/simple/exp3c_cache_vs_no_cache.png)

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

Caching reduced the end-to-end time at every worker count. Each speedup curve uses its own one-worker baseline. This explains why the cached run at two and three workers can have a slightly lower speedup while finishing about a third sooner. At ten and eleven workers, the largest percentage savings coincide with the rise in uncached times. The cached minimum was 12.40 s at nine workers, with ten workers close behind at 12.51 s.

## 4. Effect of partitions with four workers

![Execution time with four workers and one to eight partitions, with the minimum at four partitions](results/simple/exp4_partitions.png)

*Figure 7. Uncached execution time as the number of partitions changes with four workers.*

The time decreased from 122.37 s with one partition to 33.19 s with four partitions. With four partitions, all four workers can process a partition during the same stage. Adding a fifth partition increased the time to 53.07 s. If partitions take roughly the same time within each configuration, four tasks can run together and the fifth needs a second wave. That wave contains about a fifth of the data and uses one of the four slots.

From six to eight partitions, the second wave can use more slots and each partition holds less data. The time fell to 35.44 s at eight partitions, where both waves can use all four workers. Four partitions gave the lowest observed time.

## 5. Effect of workers with two partitions

![Execution time with two partitions and one to thirteen workers, with a steep drop from one to two workers and a plateau afterward](results/simple/exp5_workers.png)

*Figure 8. Uncached execution time as the number of workers changes with two partitions.*

The time fell from 120.31 s at one worker to 63.27 s at two, a 1.90× speedup. From two to thirteen workers, it stayed within 61.48–64.34 s. The minimum at ten workers was only 2.8% below the time at two workers. With two partitions, a stage processing those partitions has two tasks. A second worker lets the tasks run together, and further workers have no additional partition to process in that stage.

## Limits of the measurements

The timed experiments use one run per configuration. Each reported median equals that single measurement, and the min–max bars collapse to zero. We observed a cache improvement at every worker count and a plateau with two partitions. With one run per setting, we cannot estimate whether a small gap such as the 0.15 s between eight and nine workers would persist across runs.

All measurements are for the million-row dataset. Page 3 of the assignment specifies the large dataset for the five experiments. Page 4 also asks for a two-dataset comparison in Experiment 2. The available measurements cover the scaling curve for the large dataset. [Assignment specification](<Practical Assesment Task_with-Reg. Botnet classifier_v7.0.pdf>)
