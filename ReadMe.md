# MPML - Parallel Logistic Regression

## Start Spark and Jupyter with Docker Compose

Open Docker Desktop. In a terminal, change to this repository's directory
(`MPML-Practical-Assignement-1`), then run:

```sh
docker compose up -d
```

On the first launch, Compose builds the image. The main Dockerfile detects the
Java installation on both AMD64 and ARM64, including Apple Silicon Macs.

Open http://localhost:8890 and select `logistic_regression.ipynb`,
`cross_validation.ipynb`, or `experiments.ipynb`.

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

- `logistic_regression.ipynb`: parallel implementation and executed pipeline.
- `cross_validation.ipynb`: cross-validation and its outputs.
- `experiments.ipynb`: experiments 1-5, outputs and figures.
- `report.pdf`: experimental protocol, results and analysis.

Save the executed notebooks with their outputs before submitting them.
