# Heart Disease Risk Prediction — End-to-End MLOps

MLOps Assignment 01 (AIMLCZG523) · BITS Pilani WILP M.Tech AIML

An end-to-end, reproducible ML system that predicts the presence of heart disease from 13 clinical attributes (UCI Heart Disease, Cleveland subset) and serves it as a monitored, containerised API on Kubernetes.

![Architecture](docs/architecture.png)

| Stage | What's here |
|---|---|
| Data | `scripts/download_data.py` (UCI + checksum-verified mirrors), cleaned CSV in `data/processed/` |
| EDA | `src/heart/eda.py`, `notebooks/01_eda.ipynb`, 7 figures in `reports/figures/` |
| Modelling | sklearn `Pipeline` with custom feature engineering; Logistic Regression, Random Forest, XGBoost tuned with 5-fold stratified CV |
| Tracking | MLflow: 92 runs (parent + nested candidates), params, metrics, ROC / confusion / importance plots, model registry with `champion` alias |
| Packaging | `models/model.joblib` (full preprocessing + model pipeline), `metadata.json`, pinned `requirements.txt` |
| API | FastAPI: `/predict`, `/predict/batch`, `/health`, `/model-info`, `/metrics`, Swagger at `/docs` |
| Tests | 36 pytest tests (data, features, model, API) |
| CI/CD | GitHub Actions: lint → test → train + quality gate → Docker build + smoke test → push to GHCR (`ghcr.io/sumit4768/heart-disease-mlops`) |
| Deploy | Dockerfile (non-root, read-only FS), Kubernetes manifests (Deployment, LoadBalancer + NodePort Service, Ingress, HPA), Helm chart |
| Monitoring | Prometheus metrics + alert rules, provisioned Grafana dashboard, structured JSON request logs, input-drift counter |

## Results

| Model | CV ROC-AUC (mean ± sd) | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** (champion) | **0.907 ± 0.021** | 0.869 | 0.813 | 0.929 | 0.867 | **0.961** |
| Random Forest | 0.898 ± 0.025 | 0.852 | 0.788 | 0.929 | 0.852 | 0.947 |
| XGBoost | 0.904 ± 0.015 | 0.885 | 0.862 | 0.893 | 0.877 | 0.949 |

The champion is selected on mean CV ROC-AUC (never on the test set). Test set = 61 patients (20%, stratified).

---

## Quick start

Requires Python 3.11+ (tested on 3.12 / 3.13), Docker, and optionally Minikube.

```bash
git clone https://github.com/sumit4768/heart-disease-mlops.git
cd heart-disease-mlops
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # also installs this package (-e .)

python scripts/download_data.py    # 1. data (+ cleaned CSV)
python -m heart.eda                # 2. EDA figures -> reports/figures
python -m heart.train              # 3. tune + track 3 models, export champion (~1-2 min)
pytest -v                          # 4. tests
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # 5. browse experiments
```

Shortcuts are in the `Makefile` (`make data eda train test lint mlflow docker-build ...`).

### Serve locally (no Docker)

```bash
uvicorn api.main:app --port 8000
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @scripts/sample_request.json
# {"prediction":0,"label":"no_heart_disease","probability_disease":0.3492,"confidence":0.6508,...}
```

Open http://localhost:8000/docs for Swagger UI.

### Docker

```bash
docker build -t heart-disease-api:latest .
docker run -d --name heart-api -p 8000:8000 heart-disease-api:latest
./scripts/smoke_test.sh http://localhost:8000
docker logs heart-api            # structured JSON request logs
```

### Monitoring stack (API + Prometheus + Grafana)

```bash
docker compose up --build -d
docker compose --profile demo up -d traffic     # optional: steady demo traffic
```
* Prometheus: http://localhost:9090 (try `heart_api_predictions_total`)
* Grafana: http://localhost:3000 (admin / admin) → *Heart MLOps* folder → dashboard
* Without Grafana: `python scripts/metrics_dashboard.py http://localhost:8000` renders a PNG snapshot.

### Kubernetes (Minikube)

```bash
minikube start --cpus 2 --memory 4096
minikube image load heart-disease-api:latest           # or: eval $(minikube docker-env) && docker build ...
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
kubectl -n heart-mlops rollout status deploy/heart-api
kubectl -n heart-mlops get pods,svc

# Access option A - LoadBalancer (keep this running in a separate terminal)
minikube tunnel
kubectl -n heart-mlops get svc heart-api       # EXTERNAL-IP
./scripts/smoke_test.sh http://<EXTERNAL-IP>

# Access option B - NodePort
./scripts/smoke_test.sh http://$(minikube ip):30080
#   (Docker driver on Windows/macOS: `minikube service heart-api-nodeport -n heart-mlops --url`)

# Access option C - Ingress
minikube addons enable ingress
kubectl apply -f k8s/ingress.yaml
echo "$(minikube ip) heart-api.local" | sudo tee -a /etc/hosts
curl http://heart-api.local/health

# Optional: autoscaling and in-cluster Prometheus
minikube addons enable metrics-server && kubectl apply -f k8s/hpa.yaml
kubectl apply -f k8s/monitoring.yaml      # Prometheus on http://$(minikube ip):30090
```

Helm alternative: `helm install heart-api helm/heart-api -n heart-mlops --create-namespace`.

For a public cloud (GKE/EKS/AKS): push the image (CI pushes to `ghcr.io/sumit4768/heart-disease-mlops`), set that image in `k8s/deployment.yaml`, and `kubectl apply` — the `LoadBalancer` Service gets a public IP.

### CI/CD

`.github/workflows/ci.yml` runs on every push / PR to `main`:

1. **lint** — `ruff check` + `ruff format --check`
2. **test** — pytest with JUnit + coverage reports uploaded as artifacts
3. **train** — EDA + training (quick grids on PRs, full on main), quality gate fails the build if CV ROC-AUC < 0.85, model + MLflow store uploaded as artifacts, comparison table in the job summary
4. **docker** — builds the image with the freshly trained model, runs it, smoke-tests `/health` + `/predict`, and pushes to GHCR on `main`

Each job `needs` the previous one, so any failure stops the pipeline. Run the same stages locally with `make ci` (`scripts/ci_local.sh`).

---

## Project structure

```
├── api/                    FastAPI app (main.py) + pydantic schemas
├── src/heart/              config, data cleaning, features, EDA, training, inference
├── scripts/                download_data.py, smoke_test.sh, ci_local.sh, metrics_dashboard.py, sample_request.json
├── notebooks/              01_eda, 02_model_training, 03_inference (executed)
├── tests/                  pytest suite (data, features, model, API)
├── data/raw|processed/     original + cleaned dataset
├── models/                 model.joblib + metadata.json (champion pipeline)
├── reports/                figures, model_comparison.csv, metrics.json, logs
├── k8s/                    namespace, deployment, service, ingress, hpa, monitoring
├── helm/heart-api/         Helm chart
├── monitoring/             prometheus.yml, alerts.yml, Grafana provisioning + dashboard
├── screenshots/            evidence for the report
├── docs/                   architecture.png, video_script.md
├── .github/workflows/      ci.yml
├── Dockerfile · docker-compose.yml · Makefile · requirements*.txt · pyproject.toml
```

## Design notes

* **Imputation lives in the pipeline, not the CSV.** Only `ca` (4) and `thal` (2) are missing. Keeping NaN in the cleaned data and imputing inside the `Pipeline` avoids train/test leakage and lets the API accept requests with `ca` / `thal` omitted.
* **Engineered features.** `hr_reserve_ratio = thalach / (220 − age)` (fraction of age-predicted max heart rate reached) and `chol_age_ratio`.
* **Model selection on CV, not test.** The hold-out set is only reported.
* **Safe serialisation.** MLflow logs models with skops and an explicit trusted-type list; the API loads the joblib pipeline produced by the same run.
* **Privacy-aware logging.** Request logs carry request-id, path, status, latency and the prediction, but never the patient's clinical inputs.
* **Drift signal.** Training min/max per feature are stored in `metadata.json`; the API counts out-of-range inputs (`heart_api_input_out_of_training_range_total`) and returns a warning in the response.

> Educational project. Not a medical device and not for clinical use.
