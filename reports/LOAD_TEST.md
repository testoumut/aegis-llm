# AegisLLM Gateway Concurrency & Memory Soak Test

- **Generated (UTC):** `2027-01-01T20:08:15.422812+00:00`
- **Target:** `in-process-asgi`
- **Total Requests:** `5000`
- **Concurrency:** `32`

## Throughput & Latency Summary

| Metric | Value |
| --- | ---: |
| Duration | 12.2876 s |
| Sustained Throughput | 406.91 req/s |
| Mean Latency | 77.602 ms |
| p50 Latency | 76.350 ms |
| p95 Latency | 89.624 ms |
| p99 Latency | 103.199 ms |
| Peak Python Heap (`tracemalloc`) | 14.506 MiB |
| Process RSS Delta (`ru_maxrss`) | 25.828 MiB |
| Transport Errors | 0 |

## HTTP Status Breakdown

| Status | Count | Share |
| --- | ---: | ---: |
| `200` | 4167 | 83.34% |
| `403` | 833 | 16.66% |

## Mixed Traffic Endpoint Mix

| Endpoint | Requests |
| --- | ---: |
| `/v1/chat` | 1666 |
| `/v1/guard/prompt` | 1668 |
| `/v1/guard/tool-chain` | 1666 |

## Notes on Interpretation

- In-process ASGI runs (`target: in-process-asgi`) measure the FastAPI routing, input defense pipeline, agentic IFC taint engine, `OutputGuard`, audit logging, and Prometheus metrics overhead without external network or LLM inference latency.
- Against a live server (`--target-url http://127.0.0.1:8000`), end-to-end latency additionally includes TCP/HTTP serialization and upstream LLM generation time on `/v1/chat`.
