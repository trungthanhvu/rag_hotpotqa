# Campaign Analysis Report

- Generated at: 2026-12-03T10:30:43.858552+00:00
- Campaigns analyzed: 6

## Executive summary

| Campaign | Config | Status | Completed | Errors | Avg latency (s) | Avg tool calls | Reranker usage (%) | Avg reranker calls | Avg retrieved recall (%) | Avg read recall (%) | Avg cited recall (%) | Total tokens |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| campaign_20261201_semantic_only | semantic_only | completed | 20/20 | 0 | 240.9 | 1.00 | 0.0% | 0.00 | 87.5% | 87.5% | 62.5% | 53950 |
| campaign_20261201_lexical_only | lexical_only | completed | 20/20 | 0 | 388.5 | 1.85 | 0.0% | 0.00 | 52.5% | 0.0% | 25.0% | 75457 |
| campaign_20261202_semantic_only_kg | semantic_only_kg | completed | 20/20 | 0 | 237.3 | 1.15 | 0.0% | 0.00 | 12.5% | 12.5% | 7.5% | 91478 |
| campaign_20261201_lexical_only_kg | lexical_only_kg | completed | 20/20 | 0 | 230.0 | 1.50 | 0.0% | 0.00 | 0.0% | 0.0% | 0.0% | 75063 |
| campaign_20261201_lexical_semantic | lexical_semantic | completed_with_errors | 19/20 | 1 | 229.4 | 1.80 | 5.0% | 0.05 | 0.0% | 0.0% | 0.0% | 71218 |
| campaign_20261203_lexical_semantic_kg | lexical_semantic_kg | completed | 20/20 | 0 | 247.6 | 1.65 | 0.0% | 0.00 | 0.0% | 0.0% | 0.0% | 85218 |

## Key observations

- Best average cited recall: **semantic_only** (62.5%) in `campaign_20261201_semantic_only`.
- Total failed attempts across campaigns: **1**.
- Insufficient-evidence answers are counted when final text explicitly states the answer cannot be determined from retrieved passages.

## Average recall comparison

| Metric | lexical_only | lexical_only_kg | lexical_semantic | semantic_only | semantic_only_kg | lexical_semantic_kg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reranker usage rate | 0.0% | 0.0% | 5.0% | 0.0% | 0.0% | 0.0% |
| Average reranker calls | 0.00 | 0.00 | 0.05 | 0.00 | 0.00 | 0.00 |
| Retrieved recall (avg) | 52.5% | 0.0% | 0.0% | 87.5% | 12.5% | 0.0% |
| Read recall (avg) | 0.0% | 0.0% | 0.0% | 87.5% | 12.5% | 0.0% |
| Cited recall (avg) | 25.0% | 0.0% | 0.0% | 62.5% | 7.5% | 0.0% |

## LLM judge comparison

| Campaign | Judged questions | Avg faithfulness | Low faithfulness (<=2) | Avg correctness | Low correctness (<=2) | Avg relevance | Low relevance (<=2) | Avg completeness | Low completeness (<=2) | Avg citation_grounding | Low citation_grounding (<=2) | Low-overall (<=2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| campaign_20261201_lexical_only | 20/20 | 4.75 | 1 | 2.25 | 11 | 4.00 | 4 | 3.00 | 8 | 3.25 | 7 | 11 |
| campaign_20261201_lexical_only_kg | 20/20 | 4.50 | 2 | 1.50 | 14 | 3.50 | 6 | 2.75 | 9 | 2.75 | 9 | 13 |
| campaign_20261201_lexical_semantic | 19/20 | 4.47 | 2 | 1.58 | 13 | 3.42 | 6 | 2.90 | 8 | 2.63 | 9 | 12 |
| campaign_20261201_semantic_only | 20/20 | 4.70 | 1 | 4.50 | 2 | 5.00 | 0 | 4.50 | 2 | 4.75 | 1 | 1 |
| campaign_20261202_semantic_only_kg | 20/20 | 4.50 | 2 | 2.00 | 12 | 3.75 | 5 | 3.00 | 8 | 3.00 | 8 | 11 |
| campaign_20261203_lexical_semantic_kg | 20/20 | 4.50 | 2 | 1.50 | 14 | 3.50 | 6 | 2.75 | 9 | 2.75 | 9 | 13 |

## Campaign: campaign_20261201_lexical_only

- Path: `/Users/thavu4/Library/CloudStorage/OneDrive-PublicisGroupe/Bureau/V_Data/IA_PROJECTS/rag_hotpotqa/evaluation/campaign/campaign_20261201_lexical_only`
- Config: `lexical_only`
- Model: `ollama_chat/llama3.1:8b`
- Status: `completed`
- Tool-call budget: `25`

### Metrics

- Completed attempts: **20/20**
- Errors: **0**
- Warnings: **5**
- Insufficient-evidence answers: **11**
- Average latency: **388.53 s**
- Median latency: **327.97 s**
- Average tool calls: **1.85**
- Reranker usage rate: **0.0%**
- Average reranker calls: **0.00**
- Total tokens: **75457**
- Average retrieved recall: **52.5%**
- Average read recall: **0.0%**
- Average cited recall: **25.0%**
- Best cited recall on one question: **100.0%**

### Judge metrics

- Judged answers: **20/20**
- Low-overall answers (<=2): **11**
- Average faithfulness: **4.75 / 5**
- Low faithfulness (<=2): **1**
- Average correctness: **2.25 / 5**
- Low correctness (<=2): **11**
- Average relevance: **4.00 / 5**
- Low relevance (<=2): **4**
- Average completeness: **3.00 / 5**
- Low completeness (<=2): **8**
- Average citation_grounding: **3.25 / 5**
- Low citation_grounding (<=2): **7**

## Campaign: campaign_20261201_lexical_only_kg

- Path: `/Users/thavu4/Library/CloudStorage/OneDrive-PublicisGroupe/Bureau/V_Data/IA_PROJECTS/rag_hotpotqa/evaluation/campaign/campaign_20261201_lexical_only_kg`
- Config: `lexical_only_kg`
- Model: `ollama_chat/llama3.1:8b`
- Status: `completed`
- Tool-call budget: `25`

### Metrics

- Completed attempts: **20/20**
- Errors: **0**
- Warnings: **0**
- Insufficient-evidence answers: **20**
- Average latency: **230.03 s**
- Median latency: **247.48 s**
- Average tool calls: **1.50**
- Reranker usage rate: **0.0%**
- Average reranker calls: **0.00**
- Total tokens: **75063**
- Average retrieved recall: **0.0%**
- Average read recall: **0.0%**
- Average cited recall: **0.0%**
- Best cited recall on one question: **0.0%**

### Judge metrics

- Judged answers: **20/20**
- Low-overall answers (<=2): **13**
- Average faithfulness: **4.50 / 5**
- Low faithfulness (<=2): **2**
- Average correctness: **1.50 / 5**
- Low correctness (<=2): **14**
- Average relevance: **3.50 / 5**
- Low relevance (<=2): **6**
- Average completeness: **2.75 / 5**
- Low completeness (<=2): **9**
- Average citation_grounding: **2.75 / 5**
- Low citation_grounding (<=2): **9**

## Campaign: campaign_20261201_lexical_semantic

- Path: `/Users/thavu4/Library/CloudStorage/OneDrive-PublicisGroupe/Bureau/V_Data/IA_PROJECTS/rag_hotpotqa/evaluation/campaign/campaign_20261201_lexical_semantic`
- Config: `lexical_semantic`
- Model: `ollama_chat/llama3.1:8b`
- Status: `completed_with_errors`
- Tool-call budget: `25`

### Metrics

- Completed attempts: **19/20**
- Errors: **1**
- Warnings: **0**
- Insufficient-evidence answers: **19**
- Average latency: **229.43 s**
- Median latency: **214.84 s**
- Average tool calls: **1.80**
- Reranker usage rate: **5.0%**
- Average reranker calls: **0.05**
- Total tokens: **71218**
- Average retrieved recall: **0.0%**
- Average read recall: **0.0%**
- Average cited recall: **0.0%**
- Best cited recall on one question: **0.0%**

### Judge metrics

- Judged answers: **19/20**
- Low-overall answers (<=2): **12**
- Average faithfulness: **4.47 / 5**
- Low faithfulness (<=2): **2**
- Average correctness: **1.58 / 5**
- Low correctness (<=2): **13**
- Average relevance: **3.42 / 5**
- Low relevance (<=2): **6**
- Average completeness: **2.90 / 5**
- Low completeness (<=2): **8**
- Average citation_grounding: **2.63 / 5**
- Low citation_grounding (<=2): **9**

### Error types

- `RuntimeError`: 1

## Campaign: campaign_20261201_semantic_only

- Path: `/Users/thavu4/Library/CloudStorage/OneDrive-PublicisGroupe/Bureau/V_Data/IA_PROJECTS/rag_hotpotqa/evaluation/campaign/campaign_20261201_semantic_only`
- Config: `semantic_only`
- Model: `ollama_chat/llama3.1:8b`
- Status: `completed`
- Tool-call budget: `5`

### Metrics

- Completed attempts: **20/20**
- Errors: **0**
- Warnings: **5**
- Insufficient-evidence answers: **2**
- Average latency: **240.90 s**
- Median latency: **247.20 s**
- Average tool calls: **1.00**
- Reranker usage rate: **0.0%**
- Average reranker calls: **0.00**
- Total tokens: **53950**
- Average retrieved recall: **87.5%**
- Average read recall: **87.5%**
- Average cited recall: **62.5%**
- Best cited recall on one question: **100.0%**

### Judge metrics

- Judged answers: **20/20**
- Low-overall answers (<=2): **1**
- Average faithfulness: **4.70 / 5**
- Low faithfulness (<=2): **1**
- Average correctness: **4.50 / 5**
- Low correctness (<=2): **2**
- Average relevance: **5.00 / 5**
- Low relevance (<=2): **0**
- Average completeness: **4.50 / 5**
- Low completeness (<=2): **2**
- Average citation_grounding: **4.75 / 5**
- Low citation_grounding (<=2): **1**

## Campaign: campaign_20261202_semantic_only_kg

- Path: `/Users/thavu4/Library/CloudStorage/OneDrive-PublicisGroupe/Bureau/V_Data/IA_PROJECTS/rag_hotpotqa/evaluation/campaign/campaign_20261202_semantic_only_kg`
- Config: `semantic_only_kg`
- Model: `ollama_chat/llama3.1:8b`
- Status: `completed`
- Tool-call budget: `5`

### Metrics

- Completed attempts: **20/20**
- Errors: **0**
- Warnings: **1**
- Insufficient-evidence answers: **17**
- Average latency: **237.25 s**
- Median latency: **226.89 s**
- Average tool calls: **1.15**
- Reranker usage rate: **0.0%**
- Average reranker calls: **0.00**
- Total tokens: **91478**
- Average retrieved recall: **12.5%**
- Average read recall: **12.5%**
- Average cited recall: **7.5%**
- Best cited recall on one question: **50.0%**

### Judge metrics

- Judged answers: **20/20**
- Low-overall answers (<=2): **11**
- Average faithfulness: **4.50 / 5**
- Low faithfulness (<=2): **2**
- Average correctness: **2.00 / 5**
- Low correctness (<=2): **12**
- Average relevance: **3.75 / 5**
- Low relevance (<=2): **5**
- Average completeness: **3.00 / 5**
- Low completeness (<=2): **8**
- Average citation_grounding: **3.00 / 5**
- Low citation_grounding (<=2): **8**

## Campaign: campaign_20261203_lexical_semantic_kg

- Path: `/Users/thavu4/Library/CloudStorage/OneDrive-PublicisGroupe/Bureau/V_Data/IA_PROJECTS/rag_hotpotqa/evaluation/campaign/campaign_20261203_lexical_semantic_kg`
- Config: `lexical_semantic_kg`
- Model: `ollama_chat/llama3.1:8b`
- Status: `completed`
- Tool-call budget: `25`

### Metrics

- Completed attempts: **20/20**
- Errors: **0**
- Warnings: **0**
- Insufficient-evidence answers: **20**
- Average latency: **247.59 s**
- Median latency: **232.22 s**
- Average tool calls: **1.65**
- Reranker usage rate: **0.0%**
- Average reranker calls: **0.00**
- Total tokens: **85218**
- Average retrieved recall: **0.0%**
- Average read recall: **0.0%**
- Average cited recall: **0.0%**
- Best cited recall on one question: **0.0%**

### Judge metrics

- Judged answers: **20/20**
- Low-overall answers (<=2): **13**
- Average faithfulness: **4.50 / 5**
- Low faithfulness (<=2): **2**
- Average correctness: **1.50 / 5**
- Low correctness (<=2): **14**
- Average relevance: **3.50 / 5**
- Low relevance (<=2): **6**
- Average completeness: **2.75 / 5**
- Low completeness (<=2): **9**
- Average citation_grounding: **2.75 / 5**
- Low citation_grounding (<=2): **9**
