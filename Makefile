# Atalhos (Linux/macOS/WSL). No Windows sem make, rode os comandos da direita.
.PHONY: instalar pipeline incremental testes api fornecedor clickhouse osm docker valhalla

instalar:      ; python -m pip install -r requirements.txt
pipeline:      ; python -m telemetria.pipeline
incremental:   ; python -m telemetria.pipeline --sem-simular --incremental
testes:        ; python -m pytest -q
api:           ; uvicorn telemetria.api:app --reload
fornecedor:    ; uvicorn telemetria.fonte_api:app --port 9000
clickhouse:    ; python -m telemetria.clickhouse_carga
osm:           ; python -m telemetria.osm
docker:        ; docker compose up --build
valhalla:      ; docker compose --profile valhalla up valhalla
