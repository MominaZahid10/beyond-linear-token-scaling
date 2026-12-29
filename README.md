# Beyond Linear Token Scaling

**Does the water cost of an LLM query depend on the prompt or on the answer?**

Published per-query water estimates often scale energy with *input* tokens only. This project tests that rule by measuring GPU energy for three open-weight models, then converting energy to water.

**Main finding:** on our hardware, energy follows the length of the answer, not the prompt. The input-only rule is off by 94–151% on unseen prompts. Adding output length cuts the error to about 6% for the 1.5B and 3B models.

![Energy against input and output length](figures/energy_vs_length.png)

## Results

Mean absolute percentage error on 60 held-out Dolly-15k prompts per model. All models were fitted on the controlled grid only.

| Energy model | Qwen2.5-0.5B | Qwen2.5-1.5B | Qwen2.5-3B |
|---|---:|---:|---:|
| B0: input-only rule | 116.0% | 151.1% | 93.8% |
| C: constant | 165.1% | 198.5% | 84.6% |
| B1: refitted input line | 138.3% | 191.0% | 83.2% |
| O1: output only | 31.1% | 7.5% | 6.8% |
| **M1: input + output** | **27.7%** | **6.0%** | **5.5%** |
| M2: full quadratic | 20.7% | 5.3% | 5.8% |

- Output length explains 92–99.9% of the variance in energy across the grid.
- Quadratic attention terms did not help consistently, contrary to our initial hypothesis.
- For the 1.5B model, the input-only rule understates a long answer's water by 94% and overstates a long document's water 26-fold.

![Water per query](figures/water_per_query.png)

## Method

1. **Measure.** Qwen2.5-Instruct 0.5B, 1.5B and 3B on one NVIDIA T4, using the GPU's NVML energy counter with idle power subtracted. The grid has 4 input lengths × 4 output lengths × 3 repeats (144 runs).
2. **Fit** six energy models on the grid.
3. **Test** on 180 runs of real Dolly-15k prompts, plus 24 robustness runs (batch size 4 and 4-bit).
4. **Convert** to water: `water (mL) = energy (Wh) × (WUE + PUE × EWIF)`.

Full details are in the [paper](report/paper.pdf).

## Reproduce the analysis

No GPU is needed, because the measurements are included.

```bash
pip install -r requirements.txt
python analysis.py data/measurements.csv   # fits, ablation, water, sensitivity -> data/analysis.json
python make_assets.py                      # tables and figure data for the paper
python plots.py                            # figures in this README
```

To repeat the measurements (about 1 GPU hour), open [`notebooks/measure_energy.ipynb`](notebooks/measure_energy.ipynb) in Google Colab with a T4 GPU and run all cells.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/measure_energy.ipynb` | Energy measurement on Colab |
| `data/measurements.csv` | 348 measured runs |
| `data/env_*.json` | Idle power and software versions per session |
| `analysis.py` | Model fitting, ablation, water conversion, Sobol analysis |
| `make_assets.py`, `plots.py` | Paper tables and README figures |
| `report/` | Paper (PDF and LaTeX source) |

## Limitations

- One T4 and models up to 3B. The shape of the error is the claim, not provider-level millilitres.
- Energy comes from the on-board GPU sensor only. CodeCarbon agreed, but it reads the same counter, so it is not independent validation.
- The 0.5B model is noisy (31% median run-to-run variation).
- Test prompts are short (median 50 tokens), so they test output scaling better than input scaling.
- Water is calculated from published parameters, not metered.

## Reference

The input-only rule and water parameters come from B. Sharma et al., "The Hidden Thirst of AI," *Green*, vol. 1, no. 2, 2026. Other references are in the paper.

## AI assistance

Claude (Anthropic) was used to write code, run the analysis and draft the paper. All energy values come from real GPU runs. See Appendix A of the paper.
