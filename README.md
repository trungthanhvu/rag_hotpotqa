# rag-hotpotqa

Evaluate **lexical**, **semantic**, and **hybrid** retrieval agents on HotpotQA-style questions using local Ollama models.

This project contains:
- a retrieval agent harness in [src/harness/](./src/harness)
- a corpus preparation pipeline in [src/preprocess/](./src/preprocess)
- campaign runner and analytics tools in [evaluation/](./evaluation)
- LLM judge scoring in [judge/](./judge)

## 1) Prerequisites

- Python **3.12+**
- [`uv`](https://docs.astral.sh/uv/)
- [`ollama`](https://ollama.com/) running locally
- Required local models (defaults):
  - `llama3.1:8b` (agent/judge/reranker)
  - `bge-m3` (embeddings)

## 2) Setup

From project root:

```bash
cp .env_example .env
uv sync
```

The shell scripts run in the project virtual environment: `.venv_rag_hotpotqa`.

## 3) Configuration

Main runtime configuration is in [.env](./.env) (copy from [.env_example](./.env_example)).

Important variables:
- `ADK_MODEL` (default: `ollama_chat/llama3.1:8b`)
- `OLLAMA_HOST` (default: `http://127.0.0.1:11434`)
- `AGENT_CONFIG` (default mode config file)
- `EMBEDDING_MODEL` (default: `bge-m3`)
- `SEMANTIC_INDEX_DIR` (default: `data/vector_store`)

Agent mode configs:
- [src/harness/configs/lexical_only.yaml](./src/harness/configs/lexical_only.yaml)
- [src/harness/configs/semantic_only.yaml](./src/harness/configs/semantic_only.yaml)
- [src/harness/configs/lexical_semantic.yaml](./src/harness/configs/lexical_semantic.yaml)

## 4) Corpus preparation pipeline (optional if data already prepared)

If you already have prepared corpus files in `data/corpus/prepared`, you can skip to section 5.

### Step A — Parquet -> question markdown

```bash
PYTHONPATH=src ./.venv_rag_hotpotqa/bin/python -m preprocess.parquet_to_markdown
```

Defaults:
- input: `data/corpus/raw/parquet`
- output: `data/corpus/raw/markdown`

### Step B — Extract unique context documents

```bash
PYTHONPATH=src ./.venv_rag_hotpotqa/bin/python -m preprocess.extract_contexts
```

Defaults:
- input: `data/corpus/raw/markdown`
- output: `data/corpus/prepared`

### Step C — Build corpus catalog metadata (recommended)

```bash
PYTHONPATH=src ./.venv_rag_hotpotqa/bin/python -m preprocess.corpus_catalog
```

Produces catalog parts and index in `data/corpus/prepared/corpus_catalog`.

### Step D — Build semantic vector index (required for semantic/hybrid modes)

```bash
./build_index.sh
```

Pass-through options are supported:

```bash
./build_index.sh --folder validation
./build_index.sh --help
```

## 5) Run the interactive agent

```bash
./run_agent.sh lexical_only
```

Valid modes:
- `lexical_only`
- `semantic_only`
- `lexical_semantic`

If mode is omitted, `.env` `AGENT_CONFIG` (or default lexical config) is used.

## 6) Run evaluation campaigns

Campaign runner script: [launch_campaign.sh](./launch_campaign.sh)

General form:

```bash
./launch_campaign.sh <mode> [--questions ...] [--reference ...] [--tries ...] [--concurrency ...] [--track-level full|minimal] [--output ...]
```

### Common examples

```bash
# Default dataset (evaluation/golden_qa.yaml)
./launch_campaign.sh lexical_only

# QA20 lexical only
./launch_campaign.sh lexical_only \
  --questions evaluation/golden_qa20.yaml \
  --reference data/reference/golden_qa20.yaml

# Semantic mode with custom output folder
./launch_campaign.sh semantic_only \
  --output evaluation/campaign/campaign_YYYYMMDD_semantic_only
```

Outputs are written to `evaluation/campaign/<campaign_name>/`:
- `campaign.yaml` (run metadata + status)
- `responses.jsonl` (answers + errors + token/call metrics)
- `scores.jsonl` (document retrieval/read/citation recall)
- `tracks/` (per-question execution traces)

## 7) Judge campaign quality

Judge script: [judge/judge.py](./judge/judge.py)

```bash
./.venv_rag_hotpotqa/bin/python judge/judge.py evaluation/campaign/<campaign_folder>
```

This writes `judge.yaml` in the campaign folder with criterion scores:
- faithfulness
- correctness
- relevance
- completeness
- citation_grounding

## 8) Compare campaigns and generate a report

Analyzer script: [evaluation/analyze_campagns.py](./evaluation/analyze_campagns.py)

```bash
./.venv_rag_hotpotqa/bin/python evaluation/analyze_campagns.py \
  evaluation/campaign/<campaign_a> \
  evaluation/campaign/<campaign_b>
```

By default, this writes `evaluation/campaign/report_<timestamp>.md`.

## 9) Run tests

```bash
./.venv_rag_hotpotqa/bin/python -m pytest
```

## 10) Troubleshooting

- **`Cannot connect to host 127.0.0.1:11434`**
  - Start Ollama: `ollama serve`
  - Verify: `ollama list`
  - Ensure `.env` has correct `OLLAMA_HOST`

- **Campaign fails at startup because output exists**
  - `--output` must be a new folder path

- **Semantic mode fails due missing index/manifest**
  - Rebuild index: `./build_index.sh`

- **Model not found**
  - Pull required model(s), then retry (`ollama pull llama3.1:8b`, `ollama pull bge-m3`)

## 11) Project map

- Harness: [src/harness/](./src/harness)
- Preprocess pipeline: [src/preprocess/](./src/preprocess)
- Campaign tools: [evaluation/](./evaluation)
- Judge: [judge/](./judge)
- Tests: [tests/](./tests)

## 12) License

This project is licensed under the [MIT License](./LICENSE).
