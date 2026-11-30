# MPML Assignment — Team roadmap

**Goal:** Implement and evaluate a parallel logistic regression classifier using Python, Spark RDDs and the botnet dataset. Complete the mandatory tasks (6 points) and the optional experiments/report (4 points).

## Step 1 — Set up the project together

### 1. Work from the shared GitHub repository

The shared repository already exists. Both students work from a clone of that repository. Run the Docker commands below from the repository root, `MPML-Practical-Assignement-1`.

The repository should eventually contain:

```text
MPML-Practical-Assignement-1/
├── README.md                   # Setup and execution instructions
├── Dockerfile                  # Course Dockerfile for Linux/Windows containers
├── Dockerfile_mac              # Course Dockerfile for Apple Silicon
├── requirements.txt            # Course Python dependencies
├── entrypoint.sh               # Starts Jupyter
├── test_spark.ipynb            # Course smoke test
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

### 2. Use the course Docker environment

Both students use the Docker files supplied in the course's `Spark-Assignment` folder. This repository includes those files as supplied, including `requirements.txt`, `entrypoint.sh` and `test_spark.ipynb`. The course image uses Java 11, PySpark 3.5.5 and NumPy 2.2.1. Use this image for development, experiments and final validation. Record Docker as the environment used for the experiments, as requested in the P1 brief (p. 3).

Start Docker Desktop (or Docker Engine on Linux) and build the image from the repository root. These commands use Bash or Zsh. On Windows, run them in WSL with Docker Desktop integration enabled.

```bash
# Apple Silicon Mac
docker build -f Dockerfile_mac -t mpml-p1-course .

# Linux/Windows with Linux containers
docker build -f Dockerfile -t mpml-p1-course .
```

Start Jupyter from the same directory.

```bash
docker run --rm --name mpml-p1-course \
  -p 127.0.0.1:8890:8888 \
  -v "$PWD:/opt/local" \
  mpml-p1-course
```

On an x86-64 machine, add `-e JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64` before the final `mpml-p1-course` argument. The supplied Dockerfile sets `JAVA_HOME` to the ARM64 Java path, so this runtime option points Spark to the JDK installed on x86-64 while keeping the course file as supplied.

- Open the Jupyter link printed in the terminal. Use host port `8890` in the address, keeping the rest of the URL and the token. Docker maps that port to Jupyter's port `8888` inside the container.
- At the Jupyter root, open `test_spark.ipynb` and run all cells. The expected output is `result: 23`.
- Open `local/` in Jupyter to work in the repository. The mounted folder contains the project's `data/` directory, so a notebook at the repository root can open `data/botnet_tot_syn_l.csv`. Edits under `local/` are saved on the host.
- To stop Jupyter, run `docker stop mpml-p1-course` from another terminal. Use `docker run` again the next time. Rebuild the image when the course environment changes.

**Next task:** Create a valid `logistic_regression.ipynb` in `local/` in place of the empty placeholder. Use it to check the input format and integrate `readFile → normalize → train → accuracy` on a small sample before running the full dataset. Keep the implementation in the agreed `src/` modules and use the RDD methods allowed by the brief. `local[n]` sets the number of local execution threads. Stop the active SparkContext before creating one with a different configuration.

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

**Shared benchmark rules:** use the 1-million-row dataset and 10 gradient descent iterations. For Experiments 2–5, set learning rate to `1.5` and regularization to `0.0`. Agree on the same initial weights, timing boundaries, cache policy for Experiments 4–5 and number of repetitions; record actual partition counts and Docker CPU/RAM allocation. Measure the complete computation for caching comparisons (cache is lazy). Report the machine core count and that the experiments ran in Docker. Save the timing data and plots in `results/`.

## Step 5 — Final submission together

- [ ] `logistic_regression.ipynb`: complete parallel implementation (Student 1 + Student 2).
- [ ] `cross_validation.ipynb`: complete cross-validation (Student 2, reviewed by Student 1).
- [ ] `experiments.ipynb`: all five experiments, plots and a clean executed run (both).
- [ ] `report.pdf`: methodology, environment, DAG, graphs and critical analysis (each writes their own experiments; both review).
- [ ] Start the course Docker image, restart the kernels and run all three notebooks from top to bottom before submission. Make the submitted notebooks self-contained, or include their shared `src/` modules if permitted. Keep the large dataset out of Git and follow the professor's submission rules for data files.

**Points to clarify with the professor:** page 3 requires persistence for random fold assignments and a single disk read, but omits `cache/persist` from the allowed methods. The template also normalizes before splitting; ask whether to follow it exactly or fit normalization within each training fold to avoid leakage. Experiment 2 mentions two datasets although the report introduction specifies the large dataset only. Confirm these before final experiments.

---

*Course sources:* `Practical Assesment Task_with-Reg. Botnet classifier_v7.0.pdf`, pp. 1–6, and the Docker files supplied in `Spark-Assignment`. The repository layout and task ownership are team decisions.
