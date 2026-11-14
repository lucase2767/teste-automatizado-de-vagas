# End-to-end evaluation

61 gold requirements over 7 postings. Each repetition runs every posting once; values are the mean across repetitions with a 95% t-interval (df = repetitions - 1).

| configuration | verdict accuracy | citation precision | latency s | cost USD | LLM calls/job | unmatched gold per rep | fallbacks |
|---|---:|---:|---:|---:|---:|---|---:|
| heuristic | 4.9% [4.9%, 4.9%] | 0.0% [0.0%, 0.0%] | 0.75 [-0.26, 1.76] | 0.0000 [0.0000, 0.0000] | 0.0 | [28, 28, 28] | 0 |
| mimo-no-critic | 49.7% [27.3%, 72.2%] | 19.6% [11.9%, 27.3%] | 169.86 [101.64, 238.07] | 0.0000 [0.0000, 0.0000] | 20.0 | [10, 12, 12] | 1 |
| mimo-self-critic | 43.2% [-3.1%, 89.5%] | 18.9% [13.5%, 24.4%] | 174.56 [112.10, 237.02] | 0.0000 [0.0000, 0.0000] | 19.6 | [8, 6, 13] | 5 |
| mimo-gemini-critic | 49.2% [19.8%, 78.5%] | 22.2% [18.0%, 26.3%] | 170.96 [92.77, 249.16] | 0.0085 [-0.0029, 0.0198] | 20.6 | [7, 10, 3] | 4 |
