# Documentation

| Start here | |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Components, one turn end to end, lanes, security (English) |

Most documents below are written in Vietnamese, the language of the product and the team.

## Guides — how to run and test

| Document | About |
|---|---|
| [guides/SERVER_GUIDE.md](guides/SERVER_GUIDE.md) | Running the server, model locations, board ↔ server contract |
| [guides/E2E_FULL_FLOW.md](guides/E2E_FULL_FLOW.md) | End-to-end test: glasses, server, app server, phone |
| [guides/E2E_REAL_PHONE.md](guides/E2E_REAL_PHONE.md) | End-to-end test with a real handset |
| [guides/USAGE_STATS_DEPLOYMENT.md](guides/USAGE_STATS_DEPLOYMENT.md) | Deploying the usage statistics feature |

## Reference

| Document | About |
|---|---|
| [reference/GLASSES_PROTOCOL.md](reference/GLASSES_PROTOCOL.md) | The WebSocket and HTTP contract with the glasses firmware |
| [reference/LLM_PROVIDER.md](reference/LLM_PROVIDER.md) | LLM providers, routing per task, fallback |
| [reference/OCR_ARCHITECTURE.md](reference/OCR_ARCHITECTURE.md) | Text reading pipeline |
| [reference/APP_SERVER_ARCHITECTURE.md](reference/APP_SERVER_ARCHITECTURE.md) | The app server as seen from the voice server |
| [reference/APP_SERVER_ENDPOINTS.md](reference/APP_SERVER_ENDPOINTS.md) | App server endpoints |

## Benchmarks

| Document | About |
|---|---|
| [benchmarks/VOICE_LATENCY_BENCHMARK.md](benchmarks/VOICE_LATENCY_BENCHMARK.md) | Voice latency |
| [benchmarks/DETAILED_STAGE_LATENCY_BENCHMARK.md](benchmarks/DETAILED_STAGE_LATENCY_BENCHMARK.md) | Latency by pipeline stage |
| [benchmarks/LOAD_V2.md](benchmarks/LOAD_V2.md) | Concurrent glasses sessions |
| [benchmarks/INTENT_GOLD.md](benchmarks/INTENT_GOLD.md) | Intent accuracy on the gold set |
| [benchmarks/EXTERNAL_VALIDATION_DATASETS.md](benchmarks/EXTERNAL_VALIDATION_DATASETS.md) | External validation data |
| [benchmarks/TEST_RESULTS.md](benchmarks/TEST_RESULTS.md) | Test results |

More reports, with the scripts that produced them, are in [`../evaluations/`](../evaluations/).

## Design

[`design/specs/`](design/specs/) holds the design written before each feature, named `YYYY-MM-DD-<topic>-design.md`.
