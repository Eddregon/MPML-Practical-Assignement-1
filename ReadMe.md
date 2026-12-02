# MPML - Parallel Logistic Regression

## Start Spark and Jupyter with Docker Compose

Open Docker Desktop. In a terminal, change to this repository's directory
(`MPML-Practical-Assignement-1`), then run:

```sh
docker compose up -d
```

On the first launch, Compose builds the image. The main Dockerfile detects the
Java installation on both AMD64 and ARM64, including Apple Silicon Macs.

Open http://localhost:8890 and select a notebook under `notebooks/`.

For local development, this Compose configuration disables Jupyter token
authentication and publishes the port only on `127.0.0.1`. Keep this address
binding when using this configuration.

The repository is mounted at `/opt/local` in the container. Notebook saves and
results are written directly to this repository on the host.

```sh
# Stop the Compose container
docker compose down

# View Jupyter logs
docker compose logs -f jupyter

# Rebuild after changing the Dockerfile or requirements.txt
docker compose up -d --build
```

If the earlier manually created container `mpml-jupyter` is still running,
stop it once before starting Compose to free port 8890:

```sh
docker stop mpml-jupyter
```

## Dataset

Put `botnet_tot_syn_l.csv` in `data/` on each computer. The dataset is too large
to push to GitHub and is excluded by `.gitignore`.

## Deliverables

- [Parallel logistic regression](notebooks/logistic_regression.ipynb)
- [Cross-validation](notebooks/cross_validation.ipynb)
- [Experiments 1–5](notebooks/experiments_simple.ipynb)
- [Experimental report (PDF)](docs/report.pdf) and [Markdown source](docs/report.md)

Save the executed notebooks with their outputs before submitting them.

## Project files

- [Assignment brief](<docs/Practical Assesment Task_with-Reg. Botnet classifier_v7.0.pdf>) and [team roadmap](docs/MPML_Assignment_Roadmap.md)
- [Spark smoke test](notebooks/support/test_spark.ipynb)
- [Earlier experiments notebook](notebooks/archive/experiments.ipynb) and [its results analysis](docs/Interpretation_experiences.md)
- `src/` contains the Python modules. `results/simple/` contains the figures and timings for the report. Earlier runs are under `results/experiments/`.
