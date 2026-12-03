# Speaker Verification Initial Audit

## Materials and evidence

Reviewed the two supplied originals without changing them. Cell numbers below are one-based notebook positions.

| Material | Contents |
|---|---|
| `ML.zip` | 3,601 WAV recordings and six CSVs covering background, development enrollment and trials, evaluation enrollment and trials, and a zero-score submission template |
| `theforgecode_BT24211_a4(1).ipynb` | 23 cells. Nine executed code cells carry execution counts 1–9. Cell 9 is empty. Cell 22 has no execution count and retains a single feature extraction progress message. |

The upload contains no standalone assignment brief, competition rules, redistribution terms, checkpoints, cached features, scored trial tables, actual submission or leaderboard evidence. The notebook establishes what was implemented and what was historically printed. Official compliance, publication rights, final submission identity and leaderboard outcomes remain unverified. The original audio, identifiers and notebook outputs should be preserved privately.

## Dataset integrity

| Partition | Recordings | Metadata and protocol |
|---|---:|---|
| Background | 1,436 | 786 labeled speakers. Notebook records a seeded speaker-level split of 668 training and 118 validation speakers. |
| Development enrollment | 291 | 97 claimed speakers, three enrollment clips per speaker under the notebook protocol |
| Development verification | 456 | 1,824 trial rows, including 196 genuine and 1,628 impostor claims |
| Evaluation enrollment | 537 | 179 claimed speakers, three enrollment clips per speaker under the notebook protocol |
| Evaluation verification | 881 | 3,524 unlabeled trials. Template trial IDs match the order of evaluation trials. |

Every WAV decoded as mono 16 kHz, 16-bit PCM. Duration ranged from 0.382 to 1.030 seconds, with a median of 1.013625 seconds. The checks found zero unreadable or truncated payloads, all-zero recordings, duplicate PCM payload hashes, missing references or unreferenced WAVs. The five recording-ID sets are pairwise disjoint. Each verification recording appears in four trials. Both trial tables have unique trial IDs and claim-recording pairs, and every claim references a known enrollment ID. Background and enrollment speaker identifiers are disjoint across their three listed roles. Anonymous namespace separation cannot establish identity-level separation, and the trial tables do not provide the actual identity of every verification speaker.

## Recorded phase pipeline

- Cells 3–10 load the archive in Colab or search common local paths. The phase extractor loads audio with torchaudio, optionally resamples to 16 kHz, averages channels, removes DC, pads short input and applies 0.97 pre-emphasis. It uses a centered 512-point STFT with a Hann window of 25 ms and a 10 ms hop.
- Temporal phase differences subtract the expected advance for each frequency bin. Adjacent frequency phase differences are wrapped after subtracting π. Four cosine/sine streams encode the two differences. A relative spectral mask suppresses bins below the 55 dB range. Column-normalized 32-band Mel weights and a 12-coefficient DCT yield 48 static coefficients. Deltas and second deltas produce 144 features per retained frame.
- Energy-based frame selection uses a 30 dB relative threshold and falls back to the highest-energy frames, up to the available frame count, when fewer than 15 pass. Per-utterance mean and standard deviation normalization uses an epsilon. There is no corpus-wide fitted scaling in this path. The original run reported 15–103 frames per clip and finite 144D features. Its gain and silence examples cover one recording and do not establish general invariance. Empty, silent and very short inputs need direct tests, including a policy for whether silence should be rejected.
- Cells 12–16 implement PyTorch EM for spherical, diagonal, tied and full covariances. K-means++ with Lloyd updates is the default initialization, with random initialization also evaluated. The E-step uses log-sum-exp and accumulates occupancy, first moments and second moments in chunks. The M-step normalizes weights, re-estimates means and floors variances or covariance eigenvalues. Nearly dead components are reseeded. The recorded default uses seed 42, a covariance floor of 0.0001, up to 35 iterations and an absolute average log-likelihood tolerance of 0.0001. Recorded EM history comes from before each update. A nonfinite likelihood causes an early return with model state still present, so artifact writing should validate that state explicitly.
- The background sweep uses a speaker-held-out subset for diagnostic likelihoods, then fits each K on all background data for verification. Cell 18 pools enrolled frames and adapts means using occupancy divided by occupancy plus relevance. It reuses UBM weights and covariances. The engine averages target-minus-UBM frame log likelihoods and caches UBM frame scores by recording ID. A cache must be scoped to one feature condition to prevent stale clean scores from being reused for noisy audio.
- The phase notebook also evaluates S-Norm using speakers from the background validation subset. Z statistics use one recording per background cohort speaker and T statistics use models adapted from background enrollment evidence. The phase UBM used for score normalization was trained on all background recordings, including this cohort. This is reuse within background data, with implications for describing cohort independence. The code does not use verification labels to construct cohort statistics.
- Cells 18 and 20 contain historical ROC, probit-scaled DET, score histograms and ablation plots. ROC-AUC is not calculated. Histograms use different bin counts per class. Historical FAR/FRR assumes Boolean labels, lacks explicit input validation, and uses magnitude-sensitive finite endpoint offsets. EER interpolates between discrete operating points but returns a threshold from interpolation alongside FAR and FRR from one discrete endpoint. A clean development operating threshold should be selected directly from attainable thresholds and its rates recomputed. The EER interpolation should remain a separate statistic.

## Historical development results

All values below are notebook output in percent. No model result was reproduced during this audit.

| Sweep | Recorded development EER |
|---|---|
| Default diagonal raw LLR, K=64, relevance=16 | 12.76, with historical 95% recording-bootstrap interval [10.43, 15.92] |
| Component count K, relevance=16 | 16 → 10.20, 32 → 10.20, 64 → 12.76, 128 → 13.27, 256 → 13.78 |
| Relevance, K=16 | 4 → 8.91, 8 → 9.18, 16 → 10.20, 32 → 11.22 |
| Covariance, K=32 and relevance=16 | Spherical 13.70, diagonal 10.20, tied 7.14, full 8.67. Diagonal reused its existing model while the others used a 25-iteration limit. |
| Enrollment prefix, tuned diagonal raw LLR | One clip 23.47, two clips 12.76, three clips 8.91. Prefix selection leaves recording-order effects untested. |
| Phase feature dimensions, tuned diagonal raw LLR | Static 48D 8.67, static plus delta 96D 7.86, full 144D 8.91 |
| Scratch diagonal speaker GMM | 32.80 at K=8 versus 8.91 for MAP UBM at K=16. This comparison changes capacity as well as the fitting method. |
| Phase score normalization | 8.91 raw LLR and 8.67 with S-Norm at K=16, relevance=4. The rounded difference is approximately 0.24 percentage points. |

The notebook also records covariance and BIC/AIC diagnostics, initialization comparisons over 20 seeds and a covariance degeneracy demonstration. Development scores were used for model selection, so these numbers describe the development split. The original bootstrap resamples verification recordings, keeping the four claims per recording together. It does not account for dependence across recordings linked to the same claimed speaker, or unknown shared impostor talkers. Its interval should be described as historical and conditional on the fitted models.

## Incomplete final ensemble cell

Cell 22 defines 92D acoustic and phonetic features, combining 46 static coefficients and their deltas. It computes power-derived cepstra, pitch and periodicity proxies, zero crossings, a spectral centroid-like statistic, band energy ratios and within-utterance feature warping. The feature path omits the phase representation used in the preceding runs. The cell specifies three global tied-covariance UBMs at K=96 and nine segment UBMs at K=48, mean and weight adaptation, adaptive S-Norm with up to 120 background cohort scores, and equal fusion of global and three-segment scores. Its only retained output is progress at 1,000 of 3,601 feature extractions. There is no recorded EER, submission validation or evidence linking this cell to a Kaggle score. Whether this branch qualifies under the original phase-feature requirement depends on the missing official rules.

## Reproducibility and next experiment design

- Keep an untouched private copy of the original notebook with its outputs. Preserve the historical default, tuned phase path and incomplete ensemble as distinct configurations.
- Use the recorded tuned diagonal raw-LLR phase path, K=16 and relevance=4, as the initial research comparison. Train one compatible UBM if no checkpoint is supplied. Record ordered input metadata, feature and model parameters, runtime versions and dataset fingerprints for artifact reuse. The notebook records CPU execution and approximately 32 seconds for feature extraction and 3.49 seconds for full-background K=16 fitting in its historical environment. This workspace currently has NumPy and Matplotlib but no importable PyTorch or torchaudio installation identified through module discovery. Runtime estimates require a local pilot.
- Score clean development trials, then run a pilot with waveform-domain Gaussian noise at an exact measured RMS-power ratio, without waveform clipping. After the pilot, reuse the UBM and clean enrollment models for 30, 20, 10, 5 and 0 dB conditions as feasible. The full menu adds 2,280 verification feature extractions per noise seed across 456 unique recordings. Apply the same noise waveform to all claims on a recording for a given condition. Report per-condition EER and rates at a fixed attainable clean threshold.
- Evaluate all three index combinations at each of one and two enrollment clips and use all three clips as the reference. Keep the same development trials, UBM and relevance factor. Save subset choices and report variability across index policies separately from trial-sampling uncertainty.
- Audit claimed-speaker and verification-recording dependence before selecting a paired bootstrap. A crossed speaker-claim and recording sensitivity analysis can address the two observed sources of clustering. Any interval must specify its sampling unit, conditioning on fitted models, valid resample count and the limitation from unknown true impostor identities. Paired comparisons must apply the same weights to matched trials.
- Build the clean notebook and regression tests only after material collection is confirmed. Generate cleaned figures from actual score tables or explicitly attributed notebook outputs. Exclude audio, identifying metadata, caches, trained biometric artifacts and submissions from the prospective public ZIP pending authorization. Keep the project README and code focused on the implementation, with résumé and presentation material in separate companion documents.

## Audit status

Dataset integrity checks were executed on the supplied archive. Model observations are from source inspection and retained notebook outputs. No project files were modified, training started, scores reproduced, or research experiments run during this intake phase.
