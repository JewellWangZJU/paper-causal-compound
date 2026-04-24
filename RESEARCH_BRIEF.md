# Research Brief

## Problem Statement

Observational studies consistently show that drought and wildfire interact to reduce forest recovery, but they suffer from endogeneity: drought increases fire severity (which independently affects recovery), drought-prone sites differ systematically from mesic sites, and both drought and non-recovery may result from a common long-term climate shift. Without causal identification, we cannot distinguish whether pre-fire drought directly amplifies vegetation type conversion (VTC) or whether the correlation is spurious.

The cover letter explicitly proposes "quasi-experimental analyses that disentangle compound drivers of forest structural change" — this paper delivers that promise using the 5452-fire continental-scale VTC inventory as a natural experiment.

## Background

- **Field**: Forest Ecology + Causal Inference + Environmental Econometrics
- **Sub-area**: Quasi-experimental designs for ecological causal attribution
- **Key papers I've read**:
  1. Angrist & Pischke 2009 — Mostly Harmless Econometrics (DiD, IV, RDD)
  2. Stevens-Rumann et al. 2018 — Evidence for declining forest resilience
  3. Abatzoglou & Williams 2016 — Impact of anthropogenic climate change on wildfire
  4. Sarhadi et al. 2018 — Multidimensional risk in a nonstationary climate
  5. Callaway & Sant'Anna 2021 — DiD with multiple time periods
- **What I already tried**: The VTC Module 1 pipeline classifies fires into recovery/VTC categories based on spectral recovery and distance thresholds. Correlations between CWD and VTC rates are strong but confounded.
- **What didn't work**: Simple regression of VTC rate on pre-fire drought indices yields biased estimates because drought-prone regions also have higher CWD, lower seed availability, and different species compositions. Need quasi-experimental design.

## Constraints

- **Compute**: 1x NVIDIA A100-SXM4-40GB (GPU 3, light) + 48 CPU cores, 334GB RAM
- **Timeline**: Complete within 12-24 hours of autonomous operation
- **Target venue**: PNAS or Ecology Letters

## What I'm Looking For

- [ ] New research direction from scratch
- [x] Improvement on existing method
- [ ] Diagnostic study / analysis paper
- [ ] Other

Specifically: exploit quasi-experimental variation in drought timing relative to fire occurrence.

**Design 1 — Difference-in-Differences (DiD):**
- Treatment: fires preceded by 2+ years of below-normal CWD (drought-exposed)
- Control: fires in the same geographic region without preceding drought
- DiD exploits within-region variation in drought timing, controlling for time-invariant confounders
- Staggered adoption framework (Callaway & Sant'Anna 2021) because drought "treatment" occurs at different times

**Design 2 — Instrumental Variables (IV):**
- ENSO (MEI index) and PDO as instruments for pre-fire drought exposure
- Relevance: ENSO/PDO strongly predict regional drought in western US
- Exclusion: ENSO/PDO affect forest recovery only through drought (plausible for short-run ocean oscillations)
- First stage: ENSO/PDO → pre-fire drought intensity
- Second stage: instrumented drought → VTC probability

**Design 3 — Regression Discontinuity (RDD):**
- Sharp temporal boundaries of drought onset/cessation create quasi-random treatment assignment
- Fires occurring just before vs. just after a drought onset have similar characteristics but different drought exposure

## Domain Knowledge

- ENSO (El Niño-Southern Oscillation) drives interannual precipitation variability across western US: El Niño brings wet conditions to the Southwest, dry to the Pacific Northwest (and vice versa for La Niña)
- PDO (Pacific Decadal Oscillation) modulates ENSO effects on decadal scales
- Pre-fire drought can weaken trees through hydraulic failure and carbon starvation, making them more susceptible to fire mortality and less likely to produce viable seeds
- The drought effect on VTC may operate through multiple mechanisms: (1) reduced seed viability, (2) reduced seedling survival post-fire, (3) increased fire severity, (4) altered competitive dynamics favoring shrubs/grasses
- Propensity score matching should balance on: fire severity (dNBR), elevation, slope, aspect, pre-fire forest type, seed source distance, fire size, fire year

## Non-Goals

- Not building a prediction model — this is causal identification
- Not proposing new econometric methods — applying established methods to a novel ecological context
- Not estimating heterogeneous treatment effects across all dimensions (save for Paper B's XAI approach)
- Not doing pixel-level causal inference — fire-level aggregation

## Existing Results

- **5452 valid fires** with fire_id, state, year, CWD, dist_m, recovery fractions, limitation class
- **Natural experiment structure**: drought timing varies quasi-randomly within regions due to ENSO/PDO forcing
- **28.81% continental VTC rate** — substantial variation across fires for identifying causal effects
- **CWD range**: 240-1150 mm/yr — wide gradient for exploring effect heterogeneity
- **Full results**: /home/jewell/vtc_project/data/products/module1/full_results_summary.json
- **Per-fire JSONs**: /home/jewell/vtc_project/data/products/module1/full_results/results_*.json
