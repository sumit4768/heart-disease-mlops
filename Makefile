.PHONY: install data eda train train-quick test lint format serve mlflow docker-build docker-run smoke compose k8s-deploy k8s-delete ci dashboard

install:        ## install all dependencies
	pip install -r requirements.txt
data:           ## download + clean dataset
	python scripts/download_data.py
eda:            ## EDA figures -> reports/figures
	python -m heart.eda
train:          ## full hyper-parameter search + MLflow tracking
	python -m heart.train
train-quick:
	python -m heart.train --quick
test:
	pytest -v --cov=heart --cov=api
lint:
	ruff check . && ruff format --check .
format:
	ruff format . && ruff check . --fix
serve:          ## run API locally (no Docker)
	uvicorn api.main:app --reload --port 8000
mlflow:         ## MLflow UI on http://localhost:5000
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
docker-build:
	docker build -t heart-disease-api:latest .
docker-run:
	docker run --rm -d --name heart-api -p 8000:8000 heart-disease-api:latest
smoke:
	./scripts/smoke_test.sh http://localhost:8000
compose:        ## API + Prometheus + Grafana
	docker compose up --build -d
dashboard:
	python scripts/metrics_dashboard.py http://localhost:8000
k8s-deploy:     ## Minikube deployment
	kubectl apply -f k8s/namespace.yaml && kubectl apply -f k8s/
k8s-delete:
	kubectl delete namespace heart-mlops
ci:             ## run the CI pipeline locally
	./scripts/ci_local.sh
