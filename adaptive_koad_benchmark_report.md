# Adaptive Kernel of All Distance (AKoAD) — Benchmark Report

## Executive summary

The updated KoAD is an end-to-end trainable prototype feature model. It learns sample/prototype-dependent distance functions a(x,p) and b(x,p), a response function c(x,p), prototype positions, and a final linear margin readout. The update improves on the original KoAD on breast cancer and digits under the original C=1 comparison, but not on Wine. It does **not** outperform the strongest conventional baselines across these three datasets. These experiments support further research; they do not establish state-of-the-art performance or mathematical novelty.

## Benchmark protocol

- Datasets: Wisconsin Diagnostic Breast Cancer, UCI Wine Recognition, scikit-learn Optical Digits (8×8).
- Same repeated stratified holdout design as the previous benchmark: 10 splits, 75% training / 25% testing, random seed 42. Every method uses the same train/test indices for each repeat.
- Imputation, scaling, ANOVA initialization, K-means prototypes, neural parameters, and classifiers are fitted using the corresponding outer training split only.
- A warm-up fit/predict was discarded for the six methods in the main benchmark. The additional original-KoAD C=0.01 fairness-control row was run as a separate matched split pass; its timing should not be compared directly because no separate warm-up was discarded. The reproducible benchmark script includes this seventh method in a unified run.
- BLAS/OpenMP threads limited to one. Runtime is environment-specific.
- Adaptive settings: 48 prototypes requested; class-wise allocation yields 48 actual centers for the 2- and 3-class datasets and 40 centers for 10-class digits (4 per class); rank 4; 20 epochs; batch size 192; AdamW learning rate 0.012; epsilon initial value 0.05; initial b/a ratio 0.35; final LinearSVC C=0.01. Direct IMQ SVM uses theta=1.0.
- Accuracy standard deviations are across ten overlapping holdout splits; they are descriptive variation, not independent-sample confidence intervals.

## Mean results

### Breast Cancer Wisconsin (Diagnostic)

| Method | Accuracy (mean ± SD) | Balanced accuracy | Macro F1 | Fit (s) | Predict (s) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|
| Linear SVM (flat baseline) | 96.71% ± 0.74% | 96.50% | 96.48% | 0.0080 | 0.0020 | 0.0100 |
| Radial lift + Linear SVM | 96.78% ± 0.68% | 96.51% | 96.55% | 0.0068 | 0.0021 | 0.0090 |
| Standard RBF SVM | 97.13% ± 0.90% | 96.83% | 96.92% | 0.0072 | 0.0031 | 0.0102 |
| Direct IMQ SVM | 96.71% ± 1.36% | 96.23% | 96.46% | 0.0093 | 0.0036 | 0.0130 |
| Original KoAD + Linear SVM | 95.45% ± 1.81% | 95.42% | 95.16% | 0.0407 | 0.0040 | 0.0447 |
| Original KoAD + Linear SVM (C=0.01) | 94.13% ± 1.48% | 93.28% | 93.65% | 0.0449 | 0.0053 | 0.0502 |
| Adaptive KoAD (learned a,b,c functions) | 96.22% ± 1.15% | 95.95% | 95.95% | 0.6696 | 0.0082 | 0.6778 |

### Wine Recognition

| Method | Accuracy (mean ± SD) | Balanced accuracy | Macro F1 | Fit (s) | Predict (s) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|
| Linear SVM (flat baseline) | 97.78% ± 1.48% | 97.87% | 97.73% | 0.0054 | 0.0019 | 0.0073 |
| Radial lift + Linear SVM | 96.89% ± 1.87% | 96.91% | 96.80% | 0.0059 | 0.0024 | 0.0083 |
| Standard RBF SVM | 98.89% ± 1.17% | 98.80% | 98.84% | 0.0056 | 0.0023 | 0.0078 |
| Direct IMQ SVM | 98.89% ± 1.17% | 98.80% | 98.84% | 0.0056 | 0.0027 | 0.0083 |
| Original KoAD + Linear SVM | 98.67% ± 1.87% | 98.72% | 98.69% | 0.0303 | 0.0025 | 0.0328 |
| Original KoAD + Linear SVM (C=0.01) | 98.89% ± 1.57% | 98.96% | 98.98% | 0.0267 | 0.0026 | 0.0292 |
| Adaptive KoAD (learned a,b,c functions) | 96.67% ± 2.82% | 97.06% | 96.78% | 0.1593 | 0.0046 | 0.1639 |

### Optical Handwritten Digits

| Method | Accuracy (mean ± SD) | Balanced accuracy | Macro F1 | Fit (s) | Predict (s) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|
| Linear SVM (flat baseline) | 96.00% ± 0.46% | 95.98% | 95.98% | 0.3723 | 0.0045 | 0.3768 |
| Radial lift + Linear SVM | 96.07% ± 0.41% | 96.05% | 96.05% | 0.3484 | 0.0045 | 0.3529 |
| Standard RBF SVM | 98.13% ± 0.47% | 98.12% | 98.13% | 0.0554 | 0.0272 | 0.0826 |
| Direct IMQ SVM | 97.04% ± 0.55% | 97.04% | 97.04% | 0.1073 | 0.0191 | 0.1264 |
| Original KoAD + Linear SVM | 93.98% ± 1.43% | 93.95% | 93.94% | 0.1427 | 0.0152 | 0.1579 |
| Original KoAD + Linear SVM (C=0.01) | 86.62% ± 1.47% | 86.51% | 86.26% | 0.0999 | 0.0122 | 0.1121 |
| Adaptive KoAD (learned a,b,c functions) | 94.84% ± 1.12% | 94.84% | 94.84% | 3.6467 | 0.0561 | 3.7028 |

## Interpretation

- **Breast cancer:** Adaptive KoAD reached 96.22%, compared with 95.45% for the original KoAD at C=1 (+0.77 percentage points). It remained below Standard RBF SVM at 97.13%.
- **Wine:** Adaptive KoAD reached 96.67%, below the original KoAD at C=1 (98.67%) and below Standard RBF and direct IMQ SVM (both 98.89%).
- **Digits:** Adaptive KoAD reached 94.84%, compared with 93.98% for original KoAD at C=1 (+0.86 percentage points). Standard RBF SVM remained strongest at 98.13%; direct IMQ SVM reached 97.04%.
- **Readout fairness check:** The second original-KoAD row uses C=0.01, matching the adaptive model’s final LinearSVC C. It obtained 94.13% on breast cancer, 98.89% on Wine, and 86.62% on digits. The adaptive map was higher on breast cancer and digits, but lower on Wine. Thus the results depend strongly on readout regularization; C=0.01 is not universally suitable for the fixed old representation.
- **Cost:** Adaptive KoAD is substantially slower to train than the fixed-feature KoAD and conventional SVM baselines because it uses iterative gradient optimization of prototype-dependent functions. Prediction remains relatively light but is not the fastest on digits.
- These are fixed-default comparisons, not a fully nested hyperparameter-optimization study. A larger study should tune all methods with matched inner-CV budgets and include more datasets.

## Mathematical formulation

For sample x and prototype p_j, let Δ_j=x−p_j and define the low-rank conditioning vector

\[q_\theta(x,p_j)=\tanh(\Delta_j^T V).\]

The positive effective coordinate weights and ratio functions are

\[w_\theta(x,p_j)=\operatorname{softplus}(w_0+U^Tq_\theta)+10^{-4},\qquad r_\theta(x,p_j)=0.95\,\sigma(r_0+R^Tq_\theta).\]

We construct

\[b_\theta(x,p_j)=r_\theta\odot\sqrt{w_\theta},\qquad a_\theta(x,p_j)=\sqrt{w_\theta+b_\theta^2}.\]

Therefore a²−b²=w remains strictly positive. The response function is

\[c_\theta(x,p_j)=\operatorname{softplus}\!\left(c_{0j}+q_\theta^Tv_c+\gamma_b\,\operatorname{mean}_k b_{jk}\right)+10^{-4}.\]

The final feature is the original KoAD form with learned functions:

\[\Phi_j(x)=\frac{c_\theta(x,p_j)}{\sqrt{\sum_k\left(a_{jk}(x,p_j)^2-b_{jk}(x,p_j)^2\right)(x_k-p_{jk})^2+\epsilon_j^2}}.\]

Prototypes and the parameters defining a,b,c,epsilon are optimized using classification cross-entropy plus regularization. A LinearSVC reads the learned features after training. The algorithm uses the kernel as an explicit prototype feature map.

## Mathematical and research cautions

1. When a,b,c are constants and the metric is fixed positive, the inverse-square-root distance is an inverse-multiquadric (IMQ) radial basis form. The supplied literature review identifies prior IMQ, prototype-distance, and distance-space methods; so the fixed formula or prototype architecture alone should not be claimed as new. See the attached research review sections on IMQ equivalence and related classifiers.
2. Here a,b,c depend on the pair (x,p). This is an input-dependent similarity feature map and is **not automatically a symmetric positive-definite Mercer kernel**. The implementation therefore does not pass it to SVC as a kernel matrix; it forms explicit prototype features and uses a linear SVM readout.
3. Only a²−b² enters the denominator. Without an additional dependency (here c depends on b), a and b are not separately identifiable from the kernel response. The parameterization explicitly couples them and makes c depend on b, but further identifiability analysis is still needed.
4. The present functions are a specific low-rank trainable family. They are not an unrestricted symbolic-expression engine for arbitrary user-written a(x), b(x), and c(x). More function families (constant, linear, polynomial, trigonometric, neural, and user-specified equations) can be added as controlled model variants.
5. **Evaluation caveat:** the final readout setting C=0.01 was chosen after exploratory checks that included the same seed-42 holdout split(s) used in this development benchmark. Therefore, this result is not a fully untouched test-set estimate and may be optimistic. The next confirmation must use nested cross-validation or fresh, pre-registered split seeds, with no parameter choice based on the outer test results.
6. No claim of novelty or superiority is justified yet. A publishable contribution would need an exact algorithm definition, theory (especially positivity/identifiability/stability), broad baselines, nested hyperparameter tuning, ablations, and independent datasets.

## Files and reproduction

The Python implementation is in `adaptive_kernel_of_all_distance.py`; the complete benchmark is in `benchmark_adaptive_koad.py`. Install dependencies from `requirements_adaptive_koad.txt` and run:
```bash
uv pip install -r requirements_adaptive_koad.txt
python benchmark_adaptive_koad.py --repeats 10 --test-size 0.25 --seed 42 --epochs 20 --rank 4 --prototypes 48 --batch-size 192 --learning-rate 0.012 --epsilon 0.05 --b-ratio 0.35 --linear-C 0.01 --outdir results
```

## Dataset sources

- scikit-learn built-in Wisconsin Diagnostic Breast Cancer dataset.
- scikit-learn built-in Wine Recognition dataset (UCI Wine).
- scikit-learn built-in Optical Digits dataset (8×8 handwritten digits).
