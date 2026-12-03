# Verification and change report

| Area | Original | Research version and verification |
|---|---|---|
| Phase features and EM | In-notebook PyTorch classes | Extracted to `model.py` with methods carried over. Synthetic tests exercise short and silent audio, Gaussian density, responsibility and weight normalization, and all four covariance structures. |
| Adaptation and scoring | Mean-only MAP and raw LLR, with a historical S-Norm ablation | Preserves raw mean-frame LLR. Reuses UBM likelihoods within each condition. Synthetic MAP test checks the expected adapted mean and unchanged UBM parameters. |
| Data loading | Notebook path search, CSV and torchaudio loading | Explicit dataset root and protocol preflight. The research path decodes the available mono 16-bit PCM files directly to float and uses torchaudio for feature operations. |
| Reproducibility | Seeded notebook, no supplied fitted artifacts | Central configuration, artifact fingerprint, CPU/CUDA selector and four run modes. Clean score CSVs from training and checkpoint reload were byte-identical. Experiment-mode clean scores also matched. |
| Evaluation | EER plus test-file bootstrap | Validated tie-aware EER, AUC, finite operating threshold, paired crossed-cluster EER intervals and fixed-threshold rates. Synthetic tests cover boundaries, ties, errors and paired identity. |
| Experiments | Historical tuning, diagnostics and enrollment prefixes | Executed five measured noise conditions and six reduced enrollment policies. Historical standalone plots use recorded, rounded notebook values. |
| Final ensemble | Partially executed cell using separate 92D features | Preserved in the original upload and audited. Final submission, final model metrics and leaderboard scores remain unverified. |

## Verification status

The audit checked all 3,601 WAV payloads and all metadata tables. The full research run used 1,436 background recordings, 291 development enrollment recordings, and 456 development verification recordings. The research code uses no evaluation labels or evaluation waveform features. Development test audio never contributes to fitting or enrollment. Per-utterance normalization uses only the frames in the recording being processed. The original notebook's background-only cohort method is documented in the audit.

Eight automated tests passed. An AST comparison confirmed both packaged classes match their original notebook definitions. The notebook passed schema validation and all four default code cells ran in order in IPython. Jupyter kernel transport was blocked in the execution environment, so verification used an in-process IPython session. The 12-recording pilot passed at 10 dB, with 48 finite scores. All five full noise conditions passed achieved-SNR validation. All seven enrollment settings, including full enrollment, scored the same trials. All 1,000 paired resamples were valid for every condition. Neither synthetic tests nor metadata checks identify possible source-speaker overlap hidden behind anonymized identities.

The clean phase configuration produced 8.16% EER in this runtime. The historical notebook printed 8.91%. Applying its old EER code to the new scores also yielded 8.16%, so the computation change alone cannot explain the difference. Exact historical score reproduction is unresolved. The historical notebook records a different Torch and torchaudio environment, and no original checkpoint or raw score vector was supplied.

## Compute and artifacts

The CPU fit and background extraction took 2.25 seconds with two PyTorch threads. The initial clean run took 3.32 seconds total. Evaluation-only checkpoint reload, including clean inference and bootstrap, took about 1.2 seconds. The combined experiment run reused that UBM and finished in 6.08 seconds. Timings exclude dependency installation and archive extraction. No UBM grid, repeated noise seeds or final ensemble training was required.

The ZIP includes the notebook, source, experiment config, verification tests, aggregate reports and plots. Individual scores, models and features reside in local run outputs when generated. The original notebook and archive remain private in the original uploads. Their SHA-256 hashes are retained below.

| Original file | SHA-256 |
|---|---|
| `ML.zip` | `1c0c1d83db984816de1ec6e1f1a5f4e952966f819f6f3a8eac8456fe2f0f7bb8` |
| `theforgecode_BT24211_a4(1).ipynb` | `3a57047af9f0053e53e265fe3c2c16e21c94bce7fcd710f2f6ff7eef3d407d94` |

## Remaining checks

Confirm official assignment and redistribution terms before publishing. Exact reproduction of the historical result requires its original artifact or environment and scores. CUDA was not exercised in this run. The held-out evaluation labels, actual submissions and leaderboard evidence were unavailable. Future research could check repeat-noise variability, alternate acoustic noise types and performance on a separate authorized speaker population.
