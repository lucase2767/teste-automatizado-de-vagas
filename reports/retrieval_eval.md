# Retrieval evaluation

48 cases over 6 CVs (pt->pt: 12, en->en: 12, en->pt: 12, pt->en: 12). Search runs inside the case's CV. `hit@600c`: an accepted evidence chunk is within the first 600 characters of retrieved text, which compares chunkers at an equal context budget. Sorted by it, then MRR.

| chunker | retriever | embedder | chunks/CV | chars/chunk | hit@600c | hit@1 | hit@3 | MRR [95% CI] | random MRR | MRR pt->pt | MRR en->en | MRR en->pt | MRR pt->en |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| section (no heading) | dense | hashing | 9.2 | 149 | 0.792 | 0.562 | 0.833 | 0.706 [0.61, 0.81] | 0.418 | 0.715 | 0.688 | 0.518 | 0.903 |
| bullet (no heading) | dense | hashing | 14.5 | 94 | 0.771 | 0.542 | 0.729 | 0.656 [0.55, 0.77] | 0.312 | 0.605 | 0.558 | 0.627 | 0.833 |
| section | dense | hashing | 9.2 | 149 | 0.750 | 0.625 | 0.792 | 0.737 [0.64, 0.84] | 0.418 | 0.690 | 0.722 | 0.593 | 0.944 |
| bullet | dense | hashing | 14.5 | 94 | 0.750 | 0.479 | 0.667 | 0.611 [0.50, 0.72] | 0.312 | 0.561 | 0.542 | 0.622 | 0.718 |
| bullet | hybrid | hashing | 14.5 | 94 | 0.708 | 0.271 | 0.542 | 0.464 [0.37, 0.57] | 0.312 | 0.536 | 0.418 | 0.436 | 0.468 |
| section | hybrid | hashing | 9.2 | 149 | 0.667 | 0.375 | 0.688 | 0.585 [0.49, 0.68] | 0.418 | 0.646 | 0.572 | 0.442 | 0.679 |
| sentence | dense | hashing | 5.0 | 331 | 0.646 | 0.604 | 0.917 | 0.770 [0.68, 0.85] | 0.584 | 0.819 | 0.683 | 0.618 | 0.958 |
| bullet | bm25 | - | 14.5 | 94 | 0.604 | 0.146 | 0.396 | 0.348 [0.27, 0.44] | 0.312 | 0.536 | 0.318 | 0.244 | 0.297 |
| fixed | dense | hashing | 5.3 | 372 | 0.521 | 0.521 | 0.896 | 0.709 [0.62, 0.80] | 0.605 | 0.743 | 0.660 | 0.572 | 0.861 |
| section | bm25 | - | 9.2 | 149 | 0.479 | 0.229 | 0.583 | 0.461 [0.38, 0.55] | 0.418 | 0.635 | 0.501 | 0.357 | 0.350 |
| sentence | hybrid | hashing | 5.0 | 331 | 0.438 | 0.417 | 0.896 | 0.644 [0.56, 0.73] | 0.584 | 0.799 | 0.558 | 0.526 | 0.694 |
| fixed | hybrid | hashing | 5.3 | 372 | 0.354 | 0.354 | 0.833 | 0.601 [0.52, 0.69] | 0.605 | 0.736 | 0.549 | 0.454 | 0.667 |
| sentence | bm25 | - | 5.0 | 331 | 0.354 | 0.354 | 0.729 | 0.585 [0.50, 0.68] | 0.584 | 0.736 | 0.535 | 0.526 | 0.544 |
| fixed | bm25 | - | 5.3 | 372 | 0.292 | 0.292 | 0.750 | 0.547 [0.46, 0.64] | 0.605 | 0.722 | 0.528 | 0.399 | 0.540 |

## Does the section heading help? (hashing, dense)

| setup | MRR with heading | MRR without | MRR difference [95% CI] | hit@600c difference [95% CI] | MRR diff pt->pt | MRR diff en->en | MRR diff en->pt | MRR diff pt->en |
|---|---:|---:|---|---|---:|---:|---:|---:|
| section | 0.737 | 0.706 | +0.031 [-0.01, +0.08] | -0.042 [-0.17, +0.08] | -0.025 | +0.034 | +0.075 | +0.042 |
| bullet | 0.611 | 0.656 | -0.045 [-0.12, +0.02] | -0.021 [-0.12, +0.06] | -0.044 | -0.016 | -0.005 | -0.115 |

## Does cleaning the query help? (hashing, dense)

Clean queries drop requirement boilerplate such as "experience with".

| setup | MRR clean | MRR raw | MRR difference [95% CI] | hit@600c difference [95% CI] | MRR diff pt->pt | MRR diff en->en | MRR diff en->pt | MRR diff pt->en |
|---|---:|---:|---|---|---:|---:|---:|---:|
| fixed | 0.753 | 0.709 | +0.044 [-0.01, +0.10] | +0.062 [-0.04, +0.17] | +0.021 | +0.090 | +0.094 | -0.028 |
| sentence | 0.797 | 0.770 | +0.027 [-0.04, +0.10] | +0.042 [-0.08, +0.17] | -0.042 | +0.088 | +0.146 | -0.083 |
| section | 0.731 | 0.737 | -0.006 [-0.05, +0.04] | +0.062 [+0.00, +0.15] | +0.018 | +0.024 | -0.040 | -0.028 |
| bullet | 0.651 | 0.611 | +0.040 [-0.00, +0.10] | +0.062 [-0.02, +0.15] | +0.098 | -0.009 | +0.003 | +0.069 |
| section (no heading) | 0.700 | 0.706 | -0.006 [-0.06, +0.04] | +0.021 [+0.00, +0.06] | +0.000 | -0.001 | +0.046 | -0.069 |
| bullet (no heading) | 0.666 | 0.656 | +0.010 [-0.05, +0.07] | +0.042 [+0.00, +0.10] | +0.057 | -0.020 | +0.087 | -0.083 |
