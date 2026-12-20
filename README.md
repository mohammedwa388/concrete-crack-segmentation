# Concrete Crack Segmentation — CSE281 Course Project

**Team Crack Hunters** · Digital Image Processing (CSE281) · Alamein International University

A classical image-processing pipeline (no machine learning) that takes a raw photo of a
concrete surface, marks the cracked pixels, measures the cracked area and decides whether
the wall needs inspection.

> Status: **Final (v1.0).** Report: [`report/report.pdf`](report/report.pdf) ·
> Slides: [`report/slides.pptx`](report/slides.pptx)

---

## 1. Problem statement

The user is a building inspector who photographs concrete walls and needs to know where the
cracks are and how large they are. The pipeline takes a raw colour photo of a concrete
surface and outputs a binary crack mask, the crack area as a percentage of the image, and a
decision: "needs inspection" or "no action". A missed crack (false negative) is the costly
error, because a dangerous wall may be left unchecked. A false alarm only costs an extra
site visit.

### Input, output and metric

| Item              | Definition                                                                                          |
| ----------------- | --------------------------------------------------------------------------------------------------- |
| Input             | RGB photo, `uint8` 0–255, converted to grayscale and resized to 25 % (resolution study) |
| Output            | Binary crack mask (0/1, same size as the input), crack area (%), decision                           |
| Primary metric    | **IoU** = \|A ∩ B\| / \|A ∪ B\| between predicted and ground-truth crack pixels                     |
| Secondary metrics | Crack recall (share of true crack pixels found), absolute area error (%)                            |

**Why IoU:** cracks cover a small fraction of each image, so pixel accuracy is misleading
(predicting "no crack" everywhere would still score above 90 %). IoU ignores the true
background and only rewards overlap with the real crack.

## 2. Dataset

**Concrete Crack Segmentation Dataset** — 458 high-resolution images (4032 × 3024) of
concrete surfaces from buildings at Middle East Technical University, each with a
black-and-white mask marking the crack pixels.

- Source: <https://data.mendeley.com/datasets/jwsn7tfbrp/1>
- Licence: CC BY 4.0
- Citation: Özgenel, Ç. F. (2019). _Concrete Crack Segmentation Dataset_, Version 1.
  Mendeley Data. DOI: 10.17632/jwsn7tfbrp.1

Raw data is **not** stored in this repository. See [`data/README.md`](data/README.md) for
download instructions.

## 3. Team

| Member        | Role                             | Work package                                           | Main files                                               |
| ------------- | -------------------------------- | ------------------------------------------------------ | -------------------------------------------------------- |
| Mohamed Waly  | Tech Lead + Data & Baselines     | Problem formulation, repo, integration, loading, split | `src/data.py`, `configs/`, `README.md`                   |
| Ahmed Ashraf  | Enhancement Engineer             | Histograms, point transforms, smoothing & sharpening   | `src/enhancement.py`                                     |
| Mohamed Hosny | Restoration & Frequency Engineer | Noise models, restoration filters, DFT filters         | `src/restoration.py`, `src/frequency.py`                 |
| Yahia         | Segmentation Engineer            | Edges, thresholding, baselines                         | `src/segmentation.py`, `src/pipeline.py`                 |
| Mahmoud       | Morphology & Evaluation Engineer | Morphology, measurement, metrics, evaluation, demo     | `src/morphology.py`, `src/metrics.py`, `src/evaluate.py` |

How we work together: see [`CONTRIBUTING.md`](CONTRIBUTING.md).

## 4. Repository structure

```
concrete-crack-segmentation/
├── README.md            problem, results table, setup and run instructions
├── CONTRIBUTING.md      branches, reviews, coding rules
├── requirements.txt     pinned package versions
├── configs/             one file per pipeline configuration
├── data/                download instructions (no raw data in git)
├── notebooks/           01_image_analysis.ipynb, 02_results.ipynb
├── src/
│   ├── data.py          loading, splitting, controlled degradation
│   ├── metrics.py       MSE, PSNR, IoU, recall, area error
│   ├── enhancement.py   point operations, histograms, spatial filters
│   ├── restoration.py   noise models and restoration filters
│   ├── frequency.py     DFT, spectrum, frequency-domain filters
│   ├── segmentation.py  edge detection, thresholding, Hough transform
│   ├── morphology.py    morphological operations, hole filling, measurement
│   ├── pipeline.py      baselines and Pipelines A, B, C
│   ├── evaluate.py      test-set metrics and failure analysis
│   ├── compression.py   run-length compression of the final mask (bonus)
│   └── run_pipeline.py  full pipeline on a raw image
├── tests/               unit tests (run automatically on every push)
├── experiments/         experiment log (CSV) and saved figures
├── app/demo.py          demo application (every stage, measurements, decision)
├── report/              report.pdf, slides.pptx, report.tex, build_report.py
└── .github/workflows/   runs every test file on each push (bonus)
```

## 5. Setup

```bash
git clone https://github.com/mohammedwa388/concrete-crack-segmentation.git
cd concrete-crack-segmentation
pip install -r requirements.txt
```

Then download the dataset as described in section 2 and put its `rgb/` and `BW/` folders
inside the `data/` folder (or set the `CRACK_DATA_DIR` environment variable to the folder
that contains them).

### Run the tests

Every test file runs on its own, for example:

```bash
python tests/test_metrics.py
python tests/test_pipeline.py
```

GitHub Actions runs all of them on every push (`.github/workflows/tests.yml`).

## 6. Results

Final evaluation on the **137 test images**, run once with the settings in
[`configs/pipeline_c.json`](configs/pipeline_c.json), which were chosen on the 321
development images only (`experiments/final_test.py`).

On the 321 development images the same Pipeline C scored 0.636, so the test result
(0.624) shows the settings were not fitted to the development set. The whole test set
runs in about 31 seconds (0.23 s per image).

| Pipeline                                               | IoU (mean ± std) | Recall | Area error (%) | Time / image (s) |
| ------------------------------------------------------ | ---------------- | ------ | -------------- | ---------------- |
| Trivial baseline (threshold 127) | 0.434 ± 0.188 | 0.610 | 3.218 | 0.001 |
| Simple baseline (Otsu + 3×3 opening) | 0.051 ± 0.110 | 0.878 | 37.803 | 0.008 |
| Pipeline A (contrast stretching + threshold 100) | 0.450 ± 0.155 | 0.543 | 1.214 | 0.007 |
| Pipeline B (+ frequency low-pass + adaptive threshold) | 0.602 ± 0.118 | 0.731 | 0.296 | 0.181 |
| Pipeline C (+ morphological clean-up) | **0.624 ± 0.134** | **0.737** | **0.292** | 0.227 |

Reproduce this table with one command: `python experiments/final_test.py`.
The metrics, measurements (crack pieces, area, box) and decision of **every test image**,
for Pipeline C and both baselines: `python experiments/test_measurements.py` →
[`experiments/test_measurements.csv`](experiments/test_measurements.csv). Stage-by-stage
pictures of each kind of failure: `python experiments/failure_stages.py` →
`experiments/figures/failure_stages.png`. All results in one place:
[`notebooks/02_results.ipynb`](notebooks/02_results.ipynb).

More results (development set): the studies in `experiments/findings_*.md`, the four
ablations in [`experiments/ablations.md`](experiments/ablations.md), the noise robustness in
[`experiments/findings_noise_robustness.md`](experiments/findings_noise_robustness.md) and the failure analysis
in [`experiments/findings_failures.md`](experiments/findings_failures.md). Every run is in
[`experiments/log.csv`](experiments/log.csv).

## 7. Demo

```bash
python app/demo.py                          # choose a photo in a window
python app/demo.py data/rgb/001.jpg         # every stage, measurements and decision
python app/demo.py data/rgb/032.jpg data/BW/032.jpg   # with the true mask: shows a failure case
```

The window shows the photo after every stage of Pipeline C, the number of crack pieces, the
crack area (%), the box around the crack and the decision ("needs inspection" or
"no action"). With the true mask as a second argument it colours the errors (green found,
red missed, blue false alarm). The picture is saved to `outputs/<name>_demo.png`.

A shorter command-line version that also prints the time of every stage:

```bash
python src/run_pipeline.py data/rgb/001.jpg
```

## 8. Bonus

- **Lossless compression of the final mask:** run-length encoding (`src/compression.py`,
  tests in `tests/test_compression.py`). On the 321 development masks the mean compression
  ratio is **178.7 : 1** (min 71.9, max 374.1), against 8 : 1 for packing 8 pixels per byte;
  every mask decodes back exactly. `python experiments/compression_study.py`.
- **Unit tests with continuous integration:** all test files run on every push with GitHub
  Actions.
