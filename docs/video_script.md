# Pipeline video: recording script (about 5–6 minutes)

Record your screen with OBS, the Xbox Game Bar (Win+G) or QuickTime. Use 1080p and a large terminal font (16 pt or more).
Before you record, run these once so nothing is slow on camera: `pip install -r requirements.txt`, `docker build -t heart-disease-api .`, and `minikube start`.

| # | Time | Show on screen | Say (in your own words) |
|---|---|---|---|
| 1 | 0:00–0:20 | README with the architecture diagram | "This is an end-to-end MLOps pipeline for heart-disease risk on the UCI Cleveland data: training, tracking, CI/CD, Docker, Kubernetes and monitoring." |
| 2 | 0:20–0:45 | Repository tree in VS Code | Walk through the folders: `src/heart`, `api`, `tests`, `k8s`, `monitoring`, `.github/workflows`. |
| 3 | 0:45–1:15 | Terminal: `python scripts/download_data.py`, then open `notebooks/01_eda.ipynb` | Explain the checksum-verified download, why missing values are imputed inside the pipeline, and 2–3 EDA findings (thal, ca, cp; the max-heart-rate line). |
| 4 | 1:15–2:00 | `python -m heart.train` (the full search takes about 1 minute; start it, then cut ahead) | Explain the three models, grid and randomised search, 5-fold stratified CV, and that the champion is picked on CV ROC-AUC rather than the test set. Show the printed comparison table. |
| 5 | 2:00–2:40 | `mlflow ui`: runs table → champion run (metrics, nested candidates, artifacts) → Model registry | "Every candidate is a nested run. Parent runs hold the ROC, confusion matrix and model. The champion is registered with the `champion` alias." |
| 6 | 2:40–3:10 | `pytest -v`, then `make lint` | 36 tests covering data, features, model and API. |
| 7 | 3:10–3:50 | GitHub → Actions → the latest green run; open each job, the artifacts and the job summary | Lint → test → train with quality gate → Docker build and smoke test → GHCR. Optionally show an earlier red run where a broken test stopped the pipeline. |
| 8 | 3:50–4:30 | `docker run -p 8000:8000 heart-disease-api` → `./scripts/smoke_test.sh` → Swagger `/docs`: try `/predict` | Point out the prediction and confidence in the response, a 422 for bad input, and the non-root, health-checked image. |
| 9 | 4:30–5:15 | `kubectl apply -f k8s/...`, `kubectl -n heart-mlops get pods,svc`, `minikube tunnel`, then curl `/predict` on the EXTERNAL-IP | Explain the two replicas, probes, LoadBalancer Service and Ingress. |
| 10 | 5:15–5:50 | `docker compose up -d` plus `--profile demo up -d traffic` → Grafana dashboard → `docker logs heart-api` | Walk through the request rate, latency percentiles, prediction mix and the drift counter. Mention that the JSON logs contain no patient data. |
| 11 | 5:50–6:00 | README | Wrap up: limitations and next steps (calibration, threshold tuning, stronger drift tests). |

Tip: record each segment separately and join them; trim waiting time (pip install, image builds) in the edit.
