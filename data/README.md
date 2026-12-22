# Data

The images are **not** stored in this repository. Download them once and put them here.

## Dataset

**Concrete Crack Segmentation Dataset** — Özgenel, Ç. F. (2019), Version 1, Mendeley Data,
DOI: [10.17632/jwsn7tfbrp.1](https://doi.org/10.17632/jwsn7tfbrp.1), licence CC BY 4.0.
458 photos of concrete walls (JPEG, most 4032 × 3024, a few 3264 × 2448) and a black-and-white mask for each one
(white = crack).

## Download

1. Open <https://data.mendeley.com/datasets/jwsn7tfbrp/1> and click **Download All**.
2. Unzip it. It contains two folders: `rgb/` (the photos) and `BW/` (the masks).
3. Put both folders inside this `data/` folder:

```
data/
├── README.md     (this file)
├── rgb/          001.jpg ... 458 photos
└── BW/           001.jpg ... 458 masks
```

If you keep the data somewhere else, set the environment variable `CRACK_DATA_DIR` to the
folder that contains `rgb/` and `BW/`, for example on Windows:
`set CRACK_DATA_DIR=D:\datasets\concrete`.

## How the code uses it

- `src/data.py` → `list_pairs()` matches every photo to its mask by file name (the case of
  the extension is ignored, e.g. `rgb/357.JPG` ↔ `BW/357.jpg`).
- `load_pair()` reads the photo as grayscale, shrinks both to 25 % (1008 × 756 for most photos) and turns
  the mask into 0/1 (threshold 127, because the masks are saved as JPEG).
- `split_dev_test()` shuffles with seed 42: **321 development** images (all tuning) and
  **137 test** images (used once, in `experiments/final_test.py`).
- Check that it worked: `python -c "import sys; sys.path.insert(0,'src'); import data; print(len(data.list_pairs()))"`
  should print `458`.
