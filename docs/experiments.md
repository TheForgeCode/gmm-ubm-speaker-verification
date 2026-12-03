# Development experiments

All new rows use the same 144D feature extractor, background-trained K=16 diagonal UBM, MAP relevance 4 and raw scoring. The trials are the same 1,824 development claims on 456 recordings against 97 enrolled speakers. Each condition is scored on every trial. The project records exact configurations and metrics in `results/development_experiments.json`.

## Noise

Enrollment remains clean and uses all three permitted recordings. For each verification waveform, a stable key derived from the run seed and recording ID seeds Gaussian noise. The same noise direction is scaled to each SNR and reused for the recording's four claims. The amplitude scaling is the square root of desired noise power divided by realized noise power. No clipping or re-encoding follows mixing. The maximum post-mix SNR error was below 0.000001 dB. The experiment covers a single realization per recording.

| Verification condition | EER | 95% EER interval | ROC-AUC | EER change vs clean (pp) | 95% paired interval (pp) | FAR / FRR at clean threshold |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 8.16% | 4.83–12.71% | .9727 | 0.00 | 0.00–0.00 | 8.17% / 8.16% |
| 30 dB | 21.87% | 16.66–28.15% | .8662 | 13.70 | 7.34–20.09 | 5.84% / 46.43% |
| 20 dB | 28.57% | 22.34–35.98% | .7798 | 20.41 | 13.55–27.87 | 3.99% / 74.49% |
| 10 dB | 36.73% | 30.00–43.45% | .6857 | 28.57 | 20.55–35.91 | 4.85% / 83.16% |
| 5 dB | 39.29% | 32.42–45.65% | .6498 | 31.12 | 22.92–38.92 | 5.34% / 85.20% |
| 0 dB | 42.32% | 36.06–48.90% | .6140 | 34.16 | 26.12–41.64 | 6.27% / 88.78% |

EER increased monotonically across these measured conditions. At the clean operating threshold the dominant change was an increase in rejected genuine claims. At 30 dB, the clean threshold rejected 46.43% of genuine trials while the recalculated EER was 21.87%. Threshold movement alone cannot account for the drop in AUC. The experiment does not isolate the contribution of the phase mask, VAD or normalization, or predict performance with real-world noises.

## Enrollment

Every speaker uses the same chosen enrollment indices per condition. The six reduced-index policies cover all combinations of one or two recordings; indices are the dataset's zero-based enrollment positions. The UBM, clean verification features and UBM test likelihoods are shared. Speaker adaptations are recomputed. The design measures sensitivity to index policy across the dataset and does not sample all speaker-specific combinations jointly.

| Enrollment indices | EER | 95% EER interval | ROC-AUC | EER change vs full (pp) | 95% paired interval (pp) |
|---|---:|---:|---:|---:|---:|
| 0 | 23.98% | 17.89–31.15% | .8499 | 15.82 | 10.14–21.50 |
| 1 | 23.03% | 17.10–30.57% | .8544 | 14.87 | 8.72–21.72 |
| 2 | 17.86% | 13.43–23.65% | .9029 | 9.69 | 4.54–15.12 |
| 0, 1 | 12.41% | 7.39–18.60% | .9381 | 4.24 | 0.48–8.71 |
| 0, 2 | 12.53% | 8.37–17.74% | .9510 | 4.37 | 0.32–8.12 |
| 1, 2 | 10.81% | 7.34–15.08% | .9636 | 2.65 | −1.23–6.14 |
| 0, 1, 2 | 8.16% | 4.83–12.71% | .9727 | 0.00 | 0.00–0.00 |

Every two-clip policy had lower point EER than every one-clip policy. Index 2 gave the lowest one-clip point estimate. The paired interval for indices 1 and 2 versus full enrollment crosses zero. The comparison does not separate recording count from quantity or diversity of retained speech frames.

## Metrics and uncertainty

Sort scores in descending order and sweep through jointly tied scores. A claim is accepted when its score is at least the threshold. FAR is the accepted fraction of impostor claims and FRR is the rejected fraction of genuine claims. EER linearly interpolates between neighboring operating points in rate space. The fixed clean threshold uses the attainable finite threshold with the smallest absolute FAR–FRR gap. ROC-AUC uses trapezoids and the DET uses normal quantiles with plotted extremes clipped to 0.01% and 99.99%.

The paired percentile bootstrap draws 97 claimed IDs and 456 verification recording IDs with replacement per replicate. Each trial's weight is the product of its claim and recording multiplicities. Every condition shares the same weights, so intervals for differences compare matched trials. All 1,000 draws contained both labels. The intervals are conditional on the fitted models, selected development protocol and realized noise, and cannot model shared identities absent from the metadata. They are exploratory and do not adjust for model selection or multiple comparisons.

## Historical ablations

![Recorded historical ablation point estimates](../figures/historical_ablations.png)

These six panels use printed notebook values. Each panel has its own controlled configuration as documented in the audit. The original scratch versus MAP comparison also changed mixture capacity, so it is recorded in the audit instead of plotted as a controlled comparison. The 92D tied ensemble logged partial feature extraction only. No leaderboard or held-out EER is established.
