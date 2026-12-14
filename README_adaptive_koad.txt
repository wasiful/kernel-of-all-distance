ADAPTIVE KERNEL OF ALL DISTANCE (AKoAD)

Core model: adaptive_kernel_of_all_distance.py
Benchmark: benchmark_adaptive_koad.py
Continuation helper: continue_adaptive_koad_digits.py
Fair-readout sensitivity helper: add_fair_original_koad.py

Benchmark defaults reproduce ten repeated stratified 75/25 splits with seed 42. The requested 48 prototypes become 40 on the 10-class digits dataset due to equal per-class integer allocation. The benchmark includes Linear SVM, radial lift + Linear SVM, Gaussian RBF SVM, direct IMQ SVM, original KoAD with C=1 and C=0.01, and Adaptive KoAD.

Install: uv pip install -r requirements_adaptive_koad.txt
Run: python benchmark_adaptive_koad.py --repeats 10 --test-size 0.25 --seed 42 --epochs 20 --rank 4 --prototypes 48 --batch-size 192 --learning-rate 0.012 --epsilon 0.05 --b-ratio 0.35 --linear-C 0.01 --outdir results

Notes: The adaptive pair-dependent similarity is used as an explicit prototype feature map, not assumed to be a Mercer-positive-definite SVM kernel. All fitted transforms and learned parameters are restricted to each training split.
