# Debiased Difference-in-Differences

Final project for Causal Machine Learning (Hertie School, Fall 2026).

## Files

- `final_project.ipynb`: the paper as a Jupyter notebook. Running it top to bottom
  reproduces every number, table and figure in `final_project.pdf`.
- `final_project.pdf`: the 5-page paper (code shown only where it helps the argument).
- `results/main.csv`, `results/overlap.csv`, `results/overlap_nets.csv`,
  `results/weights.csv`: cached
  Monte Carlo results.
- `requirements.txt`: Python packages.

## How to run

1. Set the working directory to this folder.
2. `pip install -r requirements.txt`
3. Open `final_project.ipynb` and run all cells.

By default (`RUN_SIMULATION = False` in the first cell) the notebook reads the
cached results in `results/`. Set `RUN_SIMULATION = True` to rerun the full
Monte Carlo study from scratch; it takes about 3.5 hours on two CPU cores and
reproduces the cached files exactly (all seeds are fixed).

## Exporting the PDF

```
jupyter nbconvert --to pdf final_project.ipynb --execute \
  --template latex --template-file paper.tex.j2 \
  --TagRemovePreprocessor.enabled=True \
  --TagRemovePreprocessor.remove_cell_tags remove_cell \
  --TagRemovePreprocessor.remove_input_tags remove_input \
  --no-prompt
```
