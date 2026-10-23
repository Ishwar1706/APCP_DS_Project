# Run in GitHub Codespaces

Run these commands from the workspace root:

```sh
cd apcp_system
docker compose up --build -d
docker compose ps
```

Wait until all four services show `healthy`:

- `apcp-service`
- `frontend`
- `prometheus`
- `grafana`

## Verify

```sh
curl -fsS http://localhost:8000/readyz
curl -fsS http://localhost:8501/_stcore/health
curl -fsS 'http://localhost:9090/api/v1/targets?state=active'
curl -fsS http://localhost:3000/api/health
```

Prometheus should report the `apcp-service` target as `up`. In Codespaces, open the **Ports** tab and use the forwarded port links:

- `8501`: Streamlit dashboard
- `8000`: FastAPI backend
- `9090`: Prometheus
- `3000`: Grafana (`admin` / `admin`)

The Compose configuration routes service requests through `host.docker.internal` because the Codespaces Docker bridge may not resolve Compose service names between containers.

## Stop After Use

From `apcp_system`, stop and remove the running containers and Compose network:

```sh
docker compose down
```

This does not delete project files or built images. Do not add `-v` unless you intentionally want to remove Compose-managed volumes.


#NEW CMD
docker buildx create --name apcp-fresh --driver docker-container --use --bootstrap
docker compose build --builder apcp-fresh
docker compose up -d