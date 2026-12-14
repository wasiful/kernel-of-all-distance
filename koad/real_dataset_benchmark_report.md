# Real-dataset benchmark: Master Kernel classifier

## Protocol

- Three real datasets: Wisconsin Diagnostic Breast Cancer, UCI Wine Recognition, and UCI handwritten digits (8×8).
- Ten repeated stratified 75% train / 25% test holdout splits per dataset. All four models use identical train/test indices within each repeat.
- Data preprocessing, scaling, ANOVA feature weights, prototype clustering, and classifier fitting are learned using training data only.
- One warm-up fit/predict per model and dataset is discarded. Timings use `time.perf_counter`; fit time includes preprocessing and (for Master Kernel) prototype building. Total time is fit plus prediction.
- BLAS/OpenMP thread pools are limited to one thread. Timings are environment-specific.
- No model hyperparameter search was performed. Defaults: SVM C=1; Master Kernel prototypes=48, a=ANOVA auto, b=0.35a, c=1, epsilon=0.05.
- Reported standard deviations describe variation across the ten overlapping holdout splits; they are not independent-sample confidence intervals.

## Results

## Breast Cancer Wisconsin (Diagnostic)

| Method | Accuracy (mean ± SD) | Balanced accuracy | Macro F1 | Fit (s) | Predict (s) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|
| Linear SVM (flat baseline) | 96.71% ± 0.74% | 96.50% | 96.48% | 0.006817 | 0.002031 | 0.008848 |
| Radial lift + Linear SVM | 96.78% ± 0.68% | 96.51% | 96.55% | 0.007252 | 0.002363 | 0.009616 |
| Standard RBF SVM | 97.13% ± 0.90% | 96.83% | 96.92% | 0.008085 | 0.003447 | 0.011532 |
| Master-Kernel distance + Linear SVM | 95.45% ± 1.81% | 95.42% | 95.16% | 0.042322 | 0.005448 | 0.047770 |

## Wine Recognition

| Method | Accuracy (mean ± SD) | Balanced accuracy | Macro F1 | Fit (s) | Predict (s) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|
| Linear SVM (flat baseline) | 97.78% ± 1.48% | 97.87% | 97.73% | 0.005335 | 0.002045 | 0.007380 |
| Radial lift + Linear SVM | 96.89% ± 1.87% | 96.91% | 96.80% | 0.006689 | 0.002652 | 0.009342 |
| Standard RBF SVM | 98.89% ± 1.17% | 98.80% | 98.84% | 0.005668 | 0.002132 | 0.007801 |
| Master-Kernel distance + Linear SVM | 98.67% ± 1.87% | 98.72% | 98.69% | 0.032262 | 0.003562 | 0.035824 |

## Optical Handwritten Digits

| Method | Accuracy (mean ± SD) | Balanced accuracy | Macro F1 | Fit (s) | Predict (s) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|
| Linear SVM (flat baseline) | 96.00% ± 0.46% | 95.98% | 95.98% | 0.345955 | 0.003713 | 0.349668 |
| Radial lift + Linear SVM | 96.07% ± 0.41% | 96.05% | 96.05% | 0.325740 | 0.004374 | 0.330114 |
| Standard RBF SVM | 98.13% ± 0.47% | 98.12% | 98.13% | 0.051374 | 0.026782 | 0.078155 |
| Master-Kernel distance + Linear SVM | 93.98% ± 1.43% | 93.95% | 93.94% | 0.142945 | 0.012838 | 0.155782 |


## Interpretation

- The standard RBF SVM had the highest mean accuracy on all three datasets in this fixed-default comparison.
- The Master Kernel matched the RBF SVM closely on Wine (98.67% vs 98.89%) but was less accurate on breast cancer (95.45% vs 97.13%) and digits (93.98% vs 98.13%).
- The Master Kernel was slower in total fit-plus-predict time on all three datasets, mainly because it fits class-wise KMeans prototypes and transforms every sample into prototype-distance features.
- On digits, Master Kernel prediction alone was faster than RBF prediction, but its extra fitting and feature-map cost made total time about twice as high.
- These results evaluate the current implementation at its default settings. They do not prove that the mathematical family cannot perform better after properly nested hyperparameter tuning, nor do they establish a positive-definite Mercer kernel. The method is an explicit inverse-distance feature map followed by a linear SVM.

## Dataset provenance

- Breast cancer: Wisconsin Diagnostic Breast Cancer dataset; 569 samples, 30 features, 2 classes. See the [scikit-learn dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html).
- Wine: UCI Wine Recognition; 178 samples, 13 features, 3 classes. See [scikit-learn dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html).
- Digits: UCI handwritten digits copy; 1,797 samples, 64 pixel features, 10 classes. See [scikit-learn dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).

## Reproduction

```bash
uv pip install -r requirements_master_kernel.txt
python benchmark_real_datasets.py --repeats 10 --test-size 0.25 --seed 42 --outdir .
```
