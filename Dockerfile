FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY requirements-dashboard.txt requirements-cloud.txt ./
RUN pip install --no-cache-dir -r requirements-cloud.txt
COPY src ./src
COPY ui ./ui
COPY phase2_implementation/selected_model_metrics.csv phase2_implementation/temporal_precision_recall_f1.csv ./phase2_implementation/
COPY data/processed/selected_model.joblib ./data/processed/selected_model.joblib
COPY data/processed/uwezo_demo/Uwezo_TZ2017_demo.csv data/processed/uwezo_demo/profile.json ./data/processed/uwezo_demo/
RUN mkdir -p /home/elimusentry
EXPOSE 8000
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "--timeout", "120", "src.cloud:create_app()"]
