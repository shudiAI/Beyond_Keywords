# Data

No images are stored in this repository. Both datasets are public on Kaggle
and are downloaded automatically by the notebooks (kagglehub).

| Dataset  | Kaggle handle                                              | Role               | Images | Classes |
|----------|------------------------------------------------------------|--------------------|--------|---------|
| ArSL2018 | gannayasser/arabic-alphabets-sign-language-dataset-arasl   | train / val / test | 54,049 | 32      |
| AASL     | muhammadalbrham/rgb-arabic-alphabets-sign-language-dataset | external test only | 7,856  | 31      |

## Fixed splits (`results/splits/`)

| File           | Images | Content                                     |
|----------------|--------|---------------------------------------------|
| arsl_train.csv | 37,833 | ArSL2018 training set                       |
| arsl_val.csv   | 8,108  | ArSL2018 validation set                     |
| arsl_test.csv  | 8,108  | ArSL2018 in-domain test set                 |
| aasl_test.csv  | 7,856  | AASL, labels mapped to ArSL2018 class names |

Split: stratified 70/15/15, seed 42. Every notebook reads these files, so all
models are trained and tested on exactly the same images.

## Preprocessing

Grayscale -> resize to 128x128 -> repeat to 3 channels -> values in [0, 255].
AASL RGB images are converted to grayscale to match ArSL2018.

## Label mapping

AASL folder names are mapped to ArSL2018 class names in `AASL_TO_ARSL`
(`src/data.py`). ArSL2018 "yaa" has no AASL counterpart.
The mapping was verified visually (`figures/mapping_check.png`) and by checking
that no pair of letters is mutually confused (`results/mapping_check_table.csv`).

## Citation

- G. Latif et al., "ArASL: Arabic Alphabets Sign Language Dataset," *Data in Brief*, 2019.
- M. Al-Barham et al., "RGB Arabic Alphabets Sign Language Dataset," arXiv:2301.11932, 2023.
