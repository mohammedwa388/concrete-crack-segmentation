# How we work together

## Branches and pull requests

- Nobody pushes to `main`. Each task gets its own branch: `<name>/<task>`,
  for example `ahmed/frequency-filters`.
- Commit after every finished function, with a short message that says what changed
  ("Add the median filter in NumPy").
- When the task is done: push the branch, open a pull request to `main`, and ask one
  teammate to review it. The Tech Lead merges after the review is approved.
- Delete the branch after the merge and pull `main` before starting the next task.

## Code rules

- Every function has a docstring: what it takes, what it returns.
- Images are `uint8` grayscale 0..255; masks are `uint8` 0/1, the same size as the image.
- NumPy versions of the methods end with `_np` and are checked against OpenCV in `tests/`.
- Settings live in `configs/`, never hard-coded inside `src/`.
- Lines at most 95 characters (`ruff check --line-length 95 --select E,W,F`).

## Experiments

- Every run is added to `experiments/log.csv` with `src/experiment_log.py`
  (author, pipeline, stage, method, parameters, seed, time, IoU, recall).
- Tune on the **development** set only. The test set is used once, at the end.
- Each study has a script in `experiments/`, a figure in `experiments/figures/` and a
  `findings_*.md` file with what we learned.

## Tests

Run every file in `tests/` before opening a pull request, for example
`python tests/test_metrics.py`. GitHub runs all of them on every push
(`.github/workflows/tests.yml`).
