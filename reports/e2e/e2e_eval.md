# End-to-end evaluation

61 gold requirements over 7 postings. Each repetition runs every posting once; values are the mean across repetitions with a 95% t-interval (df = repetitions - 1).

| configuration | verdict accuracy | citation precision | latency s | cost USD | LLM calls/job | unmatched gold per rep | fallbacks |
|---|---:|---:|---:|---:|---:|---|---:|
| heuristic | 6.6% [6.6%, 6.6%] | 72.7% [72.7%, 72.7%] | 0.85 [-1.00, 2.70] | 0.0000 [0.0000, 0.0000] | 0.0 | [28, 28, 28] | 0 |
| mimo-no-critic | 62.8% [33.4%, 92.3%] | 24.0% [18.1%, 30.0%] | 90.24 [82.97, 97.50] | 0.0000 [0.0000, 0.0000] | 16.0 | [16, 7, 8] | 0 |
| mimo-self-critic | 60.1% [41.7%, 78.5%] | 22.5% [18.8%, 26.3%] | 143.11 [98.59, 187.64] | 0.0000 [0.0000, 0.0000] | 19.6 | [10, 7, 9] | 0 |
| mimo-gemini-critic | 59.6% [30.1%, 89.0%] | 29.5% [17.6%, 41.4%] | 104.57 [92.22, 116.91] | 0.0147 [0.0119, 0.0175] | 18.5 | [5, 5, 14] | 0 |
