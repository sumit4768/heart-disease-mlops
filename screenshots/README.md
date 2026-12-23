# Screenshots

Captured from a real run of this repository (MLflow UI, Swagger, Docker container, tests, local CI).

| File | Shows |
|---|---|
| architecture_diagram.png | System architecture |
| mlflow_01_experiment_runs.png | Experiment runs table with CV / test metrics |
| mlflow_02_run_charts.png | Metric bar charts across runs |
| mlflow_03_run_overview_lr.png | Champion run: metrics, params, nested candidate runs, tags |
| mlflow_04_run_metrics_lr.png | Champion run metric charts |
| mlflow_05_run_artifacts_lr.png / 05b | Logged artifacts (ROC curve, confusion matrix) |
| mlflow_06_compare_runs_metrics.png | Side-by-side comparison of the 3 model families |
| mlflow_07_model_registry.png | Model registry, version 1 with `champion` alias |
| api_01_swagger_ui.png / api_02 | Swagger UI and a live /predict call |
| term_01..02 | pytest (36 passed), ruff lint |
| term_03 / term_04 | Local CI mirror passing, and failing on a broken test |
| term_05 / term_06 | Docker build; container run + smoke test (healthy) |
| term_07 / term_08 | JSON request logs; Prometheus /metrics |
| term_09 | Kubernetes manifests validated against the v1.30 schema |
| ci_01_github_actions_run.png | GitHub Actions run #3 on sumit4768/heart-disease-mlops: 4 green jobs, artifacts, run history (rendered from the GitHub REST API) |
| ci_02 / ci_03 | Real job-log excerpts from that run: model comparison + metrics; 36 tests passing + Docker smoke test |
| git_01_commit_history.png | Commit history on main, all commits by sumit4768 (from the GitHub REST API) |

## Still to capture on your machine (add here before submitting)

* `ci_04_github_actions_browser.png` (optional) — the same run as seen in your browser on the Actions tab
* `k8s_01_get_pods_svc.png` — `kubectl -n heart-mlops get pods,svc` on Minikube
* `k8s_02_predict_via_service.png` — smoke test against the LoadBalancer / NodePort URL
* `monitoring_01_grafana.png` — Grafana dashboard after `docker compose up` + demo traffic
* `monitoring_02_prometheus.png` — Prometheus targets page / a query
