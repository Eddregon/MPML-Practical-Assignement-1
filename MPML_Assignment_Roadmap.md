# MPML Assignment — Team roadmap

**Goal:** Implement and evaluate a parallel logistic regression classifier using Python, Spark RDDs and the botnet dataset. Complete the mandatory tasks (6 points) and the optional experiments/report (4 points).

## Step 1 — Set up the project together

### 1. Create a shared GitHub repository

Student 1 or Student 2:
1. On [GitHub](https://github.com/new), create a **private** repository called `mpml-botnet-classifier`. Initialize it with a README.
2. Go to **Settings → Collaborators → Add people** and invite the other student's GitHub account. The invited student accepts the invitation.
3. Both students install Git and clone the same repository (replace `OWNER` with the repository owner's username):

```bash
git clone https://github.com/OWNER/mpml-botnet-classifier.git
cd mpml-botnet-classifier
```

The repository should eventually contain:

```text
mpml-botnet-classifier/
├── README.md                   # Setup and execution instructions
├── Dockerfile                  # Shared Spark/Python environment
├── .gitignore
├── .dockerignore
├── data/
│   ├── .gitkeep                # Tracked empty folder placeholder
│   └── botnet_tot_syn_l.csv     # LOCAL ONLY — not tracked by Git
├── src/
│   ├── model.py                # Student 1: train, predict, accuracy
│   ├── preprocessing.py        # Student 2: readFile, normalize
│   └── validation.py           # Student 2: cross-validation
├── experiments/
│   ├── student1.py             # Experiments 1 and 3
│   └── student2.py             # Experiments 2, 4 and 5
├── results/                    # Small timing CSVs and plots
├── logistic_regression.ipynb   # Final notebook 1
├── cross_validation.ipynb      # Final notebook 2
├── experiments.ipynb           # Final notebook 3
└── report.pdf                  # Final report
```

**Dataset:** both students download the professor's dataset separately (or share it privately if permitted) and put the same file in `data/`. Keep the original filename. Do not upload the dataset to GitHub: regular GitHub repositories reject individual files larger than 100 MiB, and the exact size of our CSV has not been checked. Git LFS is unnecessary for this project.

Create `.gitignore` **before** adding any data:

```gitignore
/data/*
!/data/.gitkeep
__pycache__/
.ipynb_checkpoints/
.venv/
.env
.DS_Store
```

Create `data/` and an empty file called `.gitkeep` inside it. In `.dockerignore`, add:

```text
.git
data/
results/
.ipynb_checkpoints/
__pycache__/
```

### 2. Create and run the Docker environment

**Tools:** Docker Desktop (or Docker Engine on Linux), Git/GitHub, Python, PySpark, NumPy, JupyterLab and Matplotlib. Use Spark in local mode; no external cluster or Hadoop installation is needed.

Both students start Docker. On Windows, use Docker Desktop with Linux containers (WSL 2 backend recommended). If the professor supplied a Dockerfile for the previous practical, reuse it and commit it. Otherwise, one student creates the following `Dockerfile` (no extension) at the root of the repository:

```dockerfile
FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-17-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir pyspark==3.5.7 numpy==1.26.4 \
    jupyterlab==4.3.5 ipykernel==6.29.5 matplotlib==3.9.2

ENV SPARK_LOCAL_IP=127.0.0.1
WORKDIR /opt/Spark-Assignment
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]
```

This is a proposed compatible environment, not a Dockerfile supplied by the professor. Keep the same versions on both computers. It must still be built and tested locally.

One student commits the initial setup (README, Dockerfile, ignore files and `.gitkeep`):

```bash
git add README.md Dockerfile .gitignore .dockerignore data/.gitkeep
git commit -m "Set up shared Spark environment"
git push origin main
```

The other student runs `git pull origin main`. Then **both students**, from the repository root, run:

```bash
docker build -t spark-jupyter .
docker run --rm --name mpml-spark -p 127.0.0.1:8888:8888 --mount "type=bind,source=${PWD},target=/opt/Spark-Assignment" spark-jupyter
```

- `docker build` creates the local image from the shared Dockerfile. Rebuild only when the environment changes. No need to push the image to GitHub.
- `docker run` starts a container; the bind mount makes the local repository (including the ignored dataset) available inside it. Notebook changes are saved on the host computer.
- Open the token URL printed in the terminal at `http://127.0.0.1:8888` (use the actual token). Create notebooks at the repository root and use paths such as `data/botnet_tot_syn_l.csv`.
- Stop with `Ctrl+C` (confirm if asked), or `docker stop mpml-spark` in another terminal. Run the same command next time; the files are preserved.

Quick Spark smoke test in a notebook (setup test only):

```python
from pyspark import SparkContext
sc = SparkContext(master="local[2]", appName="MPML-test")
print(sc.parallelize([1, 2, 3]).reduce(lambda a, b: a + b))  # 6
sc.stop()
```

For the actual assignment use `textFile` and the allowed RDD methods only. `local[n]` sets the number of local execution threads (workers in the course terminology). Stop the existing SparkContext before creating a new one with a different configuration.

### 3. Git workflow during development

After the initial setup has been pushed, each student creates their own branch from `main`:

```bash
git switch main
git pull origin main
git switch -c student1  # Student 2 uses student2 instead
```

After each completed task (example for Student 1):

```bash
git status
git add src/model.py
git commit -m "Implement parallel logistic regression"
git push -u origin student1
```

Open a pull request on GitHub (`student1` or `student2` → `main`) for the other student to review, then merge it. Before starting the next task, integrate the latest shared code into your own branch with `git fetch origin` and `git merge origin/main`. Work on separate files to avoid notebook merge conflicts; assemble the final notebooks together. Never commit large datasets, credentials or Docker images.

## Step 2 — Implement the mandatory tasks in parallel

Agree first on the common interface from the assignment: an RDD of `(X, y)` tuples, where `X` is a NumPy array of 11 floats and `y` is an integer (0 = normal traffic, 1 = botnet). Keep the exact function signatures below.

### Student 1 — Machine learning & training (`src/model.py`)

| Task | What to implement |
| --- | --- |
| `train(RDD_Xy, iterations, learning_rate, lambda_reg)` | Implement logistic regression from scratch: sigmoid, cost function, L2 regularization, parallel computation of gradients using map/reduce, and gradient descent updates of `w` and `b`. Return `(w, b)`. Print the cost at the end of **every** iteration; make cost values available for plotting without changing the required return signature. |
| `predict(w, b, X)` | Compute the probability with the sigmoid and return the predicted class (0 or 1). |
| `accuracy(w, b, RDD_Xy)` | Compute the proportion of correct predictions in parallel. |

Test with a small local dataset in the expected RDD format. Check that the cost and gradients match the subject's formulas (including its regularization scaling), that the loss decreases for a suitable learning rate, and that predictions are correct.

### Student 2 — Data processing & validation (`src/preprocessing.py`, `src/validation.py`)

| Task | What to implement |
| --- | --- |
| `readFile(filename)` | Read the CSV using `sc.textFile`, parse each row, convert the 11 features to floats and the label to an integer, and return an RDD of `(X, y)` tuples. |
| `normalize(RDD_Xy)` | Compute the mean and standard deviation of each feature using parallel map/reduce operations. Standardize the 11 features (mean 0, standard deviation 1); leave labels unchanged. Handle constant features safely. |
| Cross-validation | Implement the professor's 10-fold procedure: assign records to folds, generate the training and test RDDs for each fold, call `train()` and `accuracy()`, then print each fold's accuracy and the average. Read the file only once; ensure fold assignments remain consistent across actions. |

Student 2 can use temporary mock `train()` and `accuracy()` functions to test the fold logic while Student 1 develops the real model.

**Mandatory constraints (subject, pp. 1–3):** only `textFile`, `count`, `map`, `flatMap`, `reduce` and `reduceByKey` are listed as allowed RDD methods. Do not use `filter`, DataFrames, MLlib or scikit-learn for the implementation. Use `flatMap` for selection if needed. Avoid unnecessary data passes and never `collect()` a large RDD.

## Step 3 — Integrate and validate together

- Merge the two implementations and run the test pipeline from page 2 of the subject: `readFile → normalize → train → accuracy`.
- Replace the temporary functions in cross-validation with the real ones. Check all 10 folds, stable membership and average accuracy.
- Start with a small dataset before moving to the full file. Freeze a common working implementation before benchmarking.
- Keep the baseline free of caching for Experiment 2; handle cross-validation persistence separately.

## Step 4 — Run the optional experiments and write the report

Each student implements, runs, plots and writes the analysis of their own experiments. The distribution is **2 points each** for this part.

| Student | Experiment | Work to complete |
| --- | --- | --- |
| **Student 1** | 1 — Hyperparameters (0.5 pt) | Two graphs of cost vs. iteration: vary learning rate in the first, regularization in the second. Explain convergence. |
| **Student 1** | 3 — Caching (1.5 pts) | Draw the DAG for the entire computation; test different cache locations; produce an execution-time bar chart; identify the best strategy with the fewest cache calls; repeat the worker/partition sweep with that strategy and compare performance and speed-up against Experiment 2. |
| **Student 2** | 2 — Performance & speed-up (1 pt) | Vary workers and partitions together from 1 to `MaxCores + 3` without caching. Plot execution time and speed-up, find the optimal configuration and share all baseline timings with Student 1. |
| **Student 2** | 4 — Partitions (0.5 pt) | Fix 4 workers and vary partitions from 1 to 8. Plot execution time and explain the results. |
| **Student 2** | 5 — Workers (0.5 pt) | Fix 2 partitions and vary workers from 1 to `MaxCores + 3`. Plot execution time and explain the results. |

**Order:** Student 1 prepares Experiment 1 and Student 2 prepares/runs Experiment 2 first. Student 1 needs Experiment 2's optimal configuration and baseline timings before running Experiment 3. Student 2 then completes Experiments 4 and 5. Prepare scripts in parallel, but run timing benchmarks sequentially on the **same machine**.

**Shared benchmark rules:** use the 1-million-row dataset and 10 gradient descent iterations. For Experiments 2–5, set learning rate to `1.5` and regularization to `0.0`. Agree on the same initial weights, timing boundaries, cache policy for Experiments 4–5 and number of repetitions; record actual partition counts and Docker CPU/RAM allocation. Measure the complete computation for caching comparisons (cache is lazy). Report machine core count and whether Docker/VM was used. Save the timing data and plots in `results/`.

## Step 5 — Final submission together

- [ ] `logistic_regression.ipynb`: complete parallel implementation (Student 1 + Student 2).
- [ ] `cross_validation.ipynb`: complete cross-validation (Student 2, reviewed by Student 1).
- [ ] `experiments.ipynb`: all five experiments, plots and a clean executed run (both).
- [ ] `report.pdf`: methodology, environment, DAG, graphs and critical analysis (each writes their own experiments; both review).
- [ ] Restart kernels and verify that all three notebooks run from top to bottom. Make the submitted notebooks self-contained, or include their shared `src/` modules if permitted. Keep the large dataset out of Git; follow the professor's submission rules for data files.

**Points to clarify with the professor:** page 3 requires persistence for random fold assignments and a single disk read, but omits `cache/persist` from the allowed methods. The template also normalizes before splitting; ask whether to follow it exactly or fit normalization within each training fold to avoid leakage. Experiment 2 mentions two datasets although the report introduction specifies the large dataset only. Confirm these before final experiments.

---

*Basis:* `LAST_VERSION_Practical Assesment Task_with-Reg. Botnet classifier_v7.0.pdf`, pp. 1–6. Git/Docker layout and task ownership are proposed team decisions. Technical references: [GitHub large-file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) · [Spark 3.5.7 requirements](https://spark.apache.org/docs/3.5.7/).
