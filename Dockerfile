FROM python:3.12-slim
WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY src ./src
COPY zones.json .
COPY results ./results
COPY db/pred.sqlite ./db/pred.sqlite
RUN useradd --create-home app
USER app
EXPOSE 8000 8501
# API by default. The key is passed at run time, never baked into the image.
CMD ["python", "-m", "uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]