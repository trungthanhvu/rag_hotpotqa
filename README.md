# rag-hotpotqa

Benchmark **lexical**, **semantic**, and **hybrid** retrieval for HotpotQA-style multi-hop QA using local Ollama models.

---

## Table of contents

1. [Overview](#overview)
2. [Project structure schema](#project-structure-schema)
3. [Quick start (first successful run)](#quick-start-first-successful-run)
4. [Core concepts: retrieval modes](#core-concepts-retrieval-modes)
5. [Data and corpus pipeline](#data-and-corpus-pipeline)
6. [Evaluation campaigns](#evaluation-campaigns)
7. [Configuration reference](#configuration-reference)
8. [Advanced: rebuild corpus and semantic index](#advanced-rebuild-corpus-and-semantic-index)
9. [Troubleshooting](#troubleshooting)
10. [License](#license)

---

## Overview

### Goal

Compare retrieval strategies with reproducible metrics on HotpotQA-style multi-hop questions.

### Default models

- `llama3.1:8b` for agent/judge/reranker
- `bge-m3` for embeddings

### Main metrics

- retrieval/read/citation recall
- latency
- tool usage and token usage
- judged answer quality

### End-to-end flow

```text
HotpotQA fullwiki parquet
        ↓
raw markdown (question/context)
        ↓
prepared deduplicated corpus
        ↓
semantic index (semantic/hybrid modes)
        ↓
campaign execution
        ↓
responses + scores + judge report
```

---

## Project structure schema

```text
rag_hotpotqa/
├── .env_example
├── run_agent.sh
├── launch_campaign.sh
├── build_index.sh
├── src/
│   ├── harness/
│   │   └── configs/
│   │       ├── lexical_only.yaml
│   │       ├── semantic_only.yaml
│   │       └── lexical_semantic.yaml
│   └── preprocess/
├── data/
│   ├── corpus/
│   │   ├── raw/
│   │   │   ├── parquet/
│   │   │   └── markdown/
│   │   └── prepared/
│   ├── reference/
│   └── vector_store/
├── evaluation/
│   ├── golden_qa20.yaml
│   ├── golden_qa.yaml
│   ├── golden_qa1000.yaml
│   ├── launch_campaign.py
│   ├── campaign_metrics.py
│   └── analyze_campagns.py
├── judge/
│   └── judge.py
└── tests/
```

---

## Quick start (first successful run)

Use this section to validate your environment in minutes.

### 1) Prerequisites

- Python **3.12+**
- [`uv`](https://docs.astral.sh/uv/)
- [`ollama`](https://ollama.com/)

### 2) Setup

From project root:

```bash
cp .env_example .env
uv sync
```

The scripts use `.venv_rag_hotpotqa` as the project environment.

### 3) Pull required models (one-time)

```bash
ollama pull llama3.1:8b
ollama pull bge-m3
```

### 4) Start Ollama (terminal 1)

```bash
ollama serve
```

### 5) Run the interactive agent

```bash
./run_agent.sh lexical_only
```

Valid modes:

- `lexical_only`
- `semantic_only`
- `lexical_semantic`

If mode is omitted, `.env` `AGENT_CONFIG` is used.

### 6) (Optional) Run tests

```bash
./.venv_rag_hotpotqa/bin/python -m pytest
```

---

## Core concepts: retrieval modes

> ⚠️ **Important:** `semantic_only` and `lexical_semantic` require a built semantic index.  
> Run `./build_index.sh` first (see [Advanced: rebuild corpus and semantic index](#advanced-rebuild-corpus-and-semantic-index)).

### `lexical_only`

This mode relies on exact lexical evidence and paragraph-level grounding.

1. **Keyword extraction**
   - Calls `key_word` on the user question.
   - Produces literal terms (entities, nouns, key anchors) to drive exact matching.
2. **Ranked lexical retrieval**
   - Calls `ranked_keyword_search` with those keywords.
   - Ranks matching documents with BM25 (`rank_bm25.BM25Okapi`) per keyword.
   - Returns, for each keyword:
     - documents containing it
     - matching line numbers
     - snippet candidates
   - Pagination uses `next_offset` when more matches are needed.
3. **Paragraph grounding**
   - Calls `read_document(document, keyword_lines)` on selected matches.
   - Converts line hits into full paragraphs that truly contain the keyword.
4. **Sufficiency decision**
   - If grounded paragraphs are enough, answer directly with citations.
   - If not, perform one expansion pass:
     - `rephrase_prompt` once
     - `key_word` on the rephrased prompt
     - `similar_word` for each initial keyword
     - rerun lexical retrieval/reading with combined terms.
5. **Optional disambiguation**
   - `cross_encoder_rerank` can reorder competing lexical paragraphs before final answering.

**Strengths:** precise entity matching, high traceability to exact text.  
**Trade-off:** weaker on paraphrases or synonym-heavy questions.

### `semantic_only`

This mode uses dense retrieval from the semantic index.

1. **Semantic retrieval**
   - Calls `semantic_search(query, top_k=DEFAULT_TOP_K)`.
   - Retrieves top passages by embedding similarity.
2. **Passage vetting**
   - The model checks whether returned passages truly answer the question (not just topical similarity).
3. **Optional reranking**
   - `cross_encoder_rerank` can resolve ambiguity among semantically related candidates.
4. **Final answer**
   - Answers from the selected semantic evidence, with citations.
   - If evidence is insufficient, it must explicitly say so.

**Strengths:** robust to paraphrasing and wording mismatch.  
**Trade-off:** may surface semantically related but less exact passages.

### `lexical_semantic`

This is the hybrid mode: semantic recall + lexical precision + forced context compression.

1. **Parallel evidence collection (sequential tool calls)**
   - Extract keywords (`key_word`).
   - Retrieve semantic candidates (`semantic_search`, capped to top_k ≤ 3 in hybrid mode).
   - Retrieve lexical matches (`ranked_keyword_search`) ranked per keyword by BM25 (`rank_bm25.BM25Okapi`) and read grounded paragraphs (`read_document`).
2. **Candidate pooling**
   - Build one candidate set from:
     - semantic passages
     - lexical grounded paragraphs
3. **Mandatory deduplication**
   - Deduplicate by `(path, normalized_text)`, where normalized text is lowercased and whitespace-collapsed.
4. **Expansion pass when needed**
   - If insufficient evidence:
     - `rephrase_prompt` once
     - `key_word` on rephrased question
     - `similar_word` for each initial keyword
     - one additional lexical retrieval/reading pass
5. **Rerank gate**
   - Reranking is optional and should be used when candidate competition is high or ambiguous:
     - call `cross_encoder_rerank` when needed
     - keep top **10** candidates as final context
6. **Final answer**
   - Answer from the final selected context with citations.
   - If still insufficient, explicitly state insufficiency (no guessing).

**Strengths:** strongest balance of recall + precision for multi-hop QA.  
**Trade-off:** highest latency/tool usage among the three modes.

---

## Data and corpus pipeline

### Corpus source

HotpotQA fullwiki dataset (Hugging Face):

https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/main/fullwiki

### Local data flow in this project

- `data/corpus/raw/parquet` → raw source files
- `data/corpus/raw/markdown` → intermediate markdown
- `data/corpus/prepared` → deduplicated retrieval corpus

### Evaluation subsets included

- `evaluation/golden_qa20.yaml` (sanity subset)
- `evaluation/golden_qa.yaml` (default subset)
- `evaluation/golden_qa1000.yaml` (larger benchmark subset)

Gold references are in `data/reference/`.

---

## Evaluation campaigns

### Recommended parallel workflow (campaigns only)

Use two terminals:

- **Terminal 1 (Ollama server)**
  ```bash
  OLLAMA_NUM_PARALLEL=8 ollama serve
  ```
- **Terminal 2 (campaign runner)**
  ```bash
  ./launch_campaign.sh lexical_semantic --concurrency 8
  ```

Tips:

- Keep `OLLAMA_NUM_PARALLEL` and `--concurrency` at similar values.
- Increase/decrease both according to available CPU/RAM.
- If you run multiple campaigns at once, use unique `--output` folders.

### Run campaigns

General form:

```bash
./launch_campaign.sh <mode> [--questions ...] [--reference ...] [--tries ...] [--concurrency ...] [--track-level full|minimal] [--output ...]
```

> ⚠️ **Important:** Before running `semantic_only` or `lexical_semantic`, build the semantic index:
>
> ```bash
> ./build_index.sh
> ```

Examples:

```bash
# Default benchmark subset
./launch_campaign.sh lexical_only

# Small sanity subset (20 questions)
./launch_campaign.sh lexical_only \
  --questions evaluation/golden_qa20.yaml \
  --reference data/reference/golden_qa20.yaml

# Semantic mode with explicit output folder
./launch_campaign.sh semantic_only \
  --output evaluation/campaign/campaign_YYYYMMDD_semantic_only
```

### Judge a campaign

```bash
./.venv_rag_hotpotqa/bin/python judge/judge.py evaluation/campaign/<campaign_folder>
```

### Compare campaigns

```bash
./.venv_rag_hotpotqa/bin/python evaluation/analyze_campagns.py \
  evaluation/campaign/<campaign_a> \
  evaluation/campaign/<campaign_b>
```

### Campaign outputs and reports

Each campaign creates `evaluation/campaign/<campaign_name>/` with:

- `campaign.yaml` (metadata + status)
- `responses.jsonl` (answers, errors, token/call metrics)
- `scores.jsonl` (retrieval/read/citation recall metrics)
- `tracks/` (per-question traces)
- `judge.yaml` (added after running judge)

---

## Configuration reference

Main config file: `.env` (copy from `.env_example`).

Important variables:

- `ADK_MODEL` (default: `ollama_chat/llama3.1:8b`)
- `OLLAMA_HOST` (default: `http://127.0.0.1:11434`)
- `AGENT_CONFIG` (default mode config)
- `EMBEDDING_MODEL` (default: `bge-m3`)
- `SEMANTIC_INDEX_DIR` (default: `data/vector_store`)

Mode config files:

- `src/harness/configs/lexical_only.yaml`
- `src/harness/configs/semantic_only.yaml`
- `src/harness/configs/lexical_semantic.yaml`

---

## Advanced: rebuild corpus and semantic index

Skip this section if `data/corpus/prepared` and semantic index already exist.

### A) Parquet -> markdown

```bash
PYTHONPATH=src ./.venv_rag_hotpotqa/bin/python -m preprocess.parquet_to_markdown
```

### B) Extract unique context documents

```bash
PYTHONPATH=src ./.venv_rag_hotpotqa/bin/python -m preprocess.extract_contexts
```

### C) Build corpus catalog

```bash
PYTHONPATH=src ./.venv_rag_hotpotqa/bin/python -m preprocess.corpus_catalog
```

Output: `data/corpus/prepared/corpus_catalog`

This step enables catalog tools (for example `read_catalog`) used by retrieval modes.

### D) Build semantic vector index

```bash
./build_index.sh
```

Helpful options:

```bash
./build_index.sh --folder validation
./build_index.sh --help
```

---

## Troubleshooting

- **Cannot connect to `127.0.0.1:11434`**
  - Start Ollama: `ollama serve`
  - Verify server: `ollama list`
  - Check `.env` `OLLAMA_HOST`

- **Campaign output folder already exists**
  - Use a new `--output` folder path

- **Semantic mode fails (missing index/manifest)**
  - Rebuild with `./build_index.sh`

- **Model not found**
  - Pull models: `ollama pull llama3.1:8b` and `ollama pull bge-m3`

---

## License

This project is licensed under the [MIT License](./LICENSE).
