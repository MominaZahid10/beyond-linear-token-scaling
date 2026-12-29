# Beyond Linear Token Scaling

**What uses more water: asking an AI a long question, or getting a long answer?**

AI models run on computers that use electricity, and both cooling those computers and generating that electricity use water. A published method estimates the water behind each AI query from the length of the *question* alone. We measured real energy use to see whether that works.

**It doesn't. In our tests, the length of the answer is what matters.**

![Water per query: our measurements compared with the question-only estimate](figures/water_per_query.png)

*Blue is based on our measurements. Orange is what the question-only method predicts. "In" is the length of the question and "out" is the length of the answer, in tokens (small chunks of text). The two match for "Chat" because we used it as the starting point.*

## What we found

- **Long answers cost much more than the old method suggests.** It missed 94% of the water behind a long answer.
- **Long questions cost much less.** For a long document with a short reply, it guessed 26 times too high.
- **Counting the answer fixes most of the problem.** On questions our method had not seen before, the average error fell from 151% to 6% for the mid-sized model shown here. The largest model improved by a similar amount. The smallest was harder to predict, with 28% error.

So if AI companies shared how long their answers are, water estimates would be far easier to compare.

## How we did it

1. Ran three small open AI models (Qwen2.5) on one graphics card and measured the energy each query used.
2. Tried different question and answer lengths, then tested our method on 60 real prompts per model.
3. Converted energy into water using published figures.

The full details are in the [paper](report/paper.pdf).

## Try it yourself

Our measurements are included, so you don't need a graphics card:

```bash
pip install -r requirements.txt
python analysis.py data/measurements.csv
python plots.py
```

To repeat the measurements, open [the notebook](notebooks/measure_energy.ipynb) in Google Colab, choose a T4 GPU and run all cells. It takes about an hour.

## What's in here

- `notebooks/`: the experiment
- `data/`: our 348 measurements
- `analysis.py`, `plots.py`, `make_assets.py`: the analysis, charts and paper tables
- `report/`: the paper

## Keep in mind

We tested small models on a single graphics card, so the exact numbers won't match large commercial systems. Water was calculated, not measured directly.

## Credits

The question-only method and the water figures come from Sharma et al., "The Hidden Thirst of AI" (2026). Claude (Anthropic) helped write the code, run the analysis and draft the paper. All energy measurements come from our own experiments.
