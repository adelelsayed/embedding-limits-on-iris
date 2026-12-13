# Raw results

Evidence files for the numbers in [../RESULTS.md](../RESULTS.md).

| file | what it is |
|---|---|
| `critical_n_replication_paper_settings.json` | **The result that validates the fitter.** Authors' loss, temperature 0.1, Adam lr 0.01, patience 1000, max-accuracy-observed criterion, exhaustive scan. Reproduces their Table 6 at d=4 (10) and d=6 (19). |
| `critical_n_replication_binsearch_BUGGY.json` | Same settings but with the authors' galloping+binary search. Reports d=4 → 7, which is **wrong**: success is non-monotone in n (n=8 fails while n=9 and n=10 solve), so bisection collapses the upper half and never tests 9 or 10. Kept as the counter-example. |
| `critical_n_replication_scale20.json` | Earlier run at logit scale 20 (T=0.05) scoring only the *final* parameters rather than the training maximum. Overshoots. Kept to show which of the three differences mattered. |
| `replication_papersettings.log` | Console output of the validating run. |
| `run_d_50046.log` | The 50,046-document IRIS run: insert timings, HNSW build time, bit-exact fidelity check, exact vs HNSW recall at k=2/10/20. |

The three `critical_n_*` files together isolate what caused an apparent
discrepancy with the paper: not the temperature, but the success criterion
(training maximum vs final parameters) and the search strategy.
