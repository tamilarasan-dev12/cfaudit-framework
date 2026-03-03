FROM python:3.11-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -r cfaudit_framework/requirements.txt
CMD ["python", "-m", "uvicorn", "cfaudit_framework.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
