FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY telemetria/ telemetria/
COPY sql/ sql/
COPY clickhouse/ clickhouse/
COPY data/osm/ data/osm/
COPY tests/ tests/
# gera o data lake e o relatório na construção da imagem; a API sobe servindo a camada gold
RUN python -m telemetria.pipeline --sem-mapas --sem-osm && python -m pytest -q
EXPOSE 8000
CMD ["uvicorn", "telemetria.api:app", "--host", "0.0.0.0", "--port", "8000"]
