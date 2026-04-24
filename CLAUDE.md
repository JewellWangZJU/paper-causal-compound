# Project: Causal-Compound

## Pipeline Status

```yaml
stage: paper-complete
idea: "Quasi-experimental evidence for drought amplification of post-fire forest non-recovery across the western US"
contract: ""
current_branch: "master"
baseline: ""
training_status: idle
language: en
active_tasks: []
next: "Submit to PNAS or Ecology Letters"
last_updated: "2026-04-24"
review_score: "8.3/10 — accept with minor revisions"
```

## Project Constraints

- GPU: 1x NVIDIA A100-SXM4-40GB (CUDA_VISIBLE_DEVICES=3), light usage
- CPU: 48 cores, 334GB RAM (primary compute for causal inference)
- Compute budget: ~2 A100-GPU-hours + heavy CPU
- All training scripts MUST set `CUDA_VISIBLE_DEVICES=3` before launching
- Python 3.10.12
- Target venue: PNAS or Ecology Letters

## Non-Goals

- Not building a predictive model — this is causal identification
- Not proposing new ML methods — focus is on causal econometric design
- Not doing pixel-level analysis — fire-level aggregation
- Not replicating the XAI study (Paper B) — complementary causal approach

## Compute Budget

- 1x A100-40GB (GPU 3), local — light usage for doubly-robust neural nets
- Primary computation on 48 CPU cores (matching, IV estimation, bootstrap)
- ~2 GPU-hours total
- Heavy CPU for propensity score estimation and bootstrap inference

## Review Configuration

- Use /auto-review-loop (Claude self-review mode)
- Do NOT attempt Codex MCP or llm-chat MCP calls — no external API keys configured
- Self-review with maximum adversarial scrutiny
- Target: score 8+/10 with verdict "accept" or "ready for submission"

## Data Sources

- VTC Module 1 results (5452 fires): /home/jewell/vtc_project/data/products/module1/
- Pre-fire drought indices: PDSI/SPEI from gridMET (1, 2, 3, 5 year windows before fire)
- ENSO indices (MEI): NOAA Climate Prediction Center
- PDO index: NOAA/JISAO
- Fire severity (dNBR/RBR): MTBS via GEE
- Topography: SRTM via GEE
- Species composition proxy: NLCD forest type + FIA (partially loaded for 5 states)
- Soil properties: POLARIS/gSSURGO via GEE

## Existing Code to Reuse

- GEE authentication and data access: /home/jewell/vtc_project/code/module1/gee/
- VTC fire filtering and config: /home/jewell/vtc_project/code/utils/config.py
- I/O helpers: /home/jewell/vtc_project/code/utils/io_helpers.py
