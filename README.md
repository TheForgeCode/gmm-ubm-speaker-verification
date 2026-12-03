# Robust Speaker Verification using Phase-Based Acoustic Features and GMM-UBM

A PyTorch study of text-dependent speaker verification on short recordings of the word “stop.” Given an enrollment model and a test recording, the system scores whether the recording matches the claimed speaker. The coursework implementation uses phase-derived frame features, custom Gaussian mixture EM and MAP adaptation. The research pipeline measures the model's sensitivity to additive noise and reduced enrollment.

## Pipeline

```mermaid
flowchart TD
    B["Background recordings"] --> F["Phase features"]
    F --> U["Universal background model"]
    E["Clean enrollment subsets"] --> M["MAP speaker means"]
    U --> M
    T["Clean or noisy verification audio"] --> V["Verification phase features"]
    V --> S["Mean frame log-likelihood ratio"]
    U --> S
    M --> S
    S --> R["EER, ROC, DET and paired intervals"]
```

The extractor uses 25 ms Hann windows, a 10 ms hop, a 512-point STFT and four sine/cosine streams of phase differences. Mel pooling and a DCT produce 48 static coefficients. Two orders of temporal differences give 144 dimensions. The research configuration uses one 16-component diagonal UBM and mean-only MAP with relevance 4. Scoring uses raw log-likelihood ratios.

## Development results

| Condition | Development EER |
|---|---:|
| Clean verification, three enrollment clips | 8.16% |
| Additive Gaussian noise at 30 dB SNR | 21.87% |
| Additive Gaussian noise at 10 dB SNR | 36.73% |
| Additive Gaussian noise at 0 dB SNR | 42.32% |
| One clean enrollment clip, across index policies | 17.86–23.98% |
| Two clean enrollment clips, across index policies | 10.81–12.53% |

The clean run had ROC-AUC 0.9727 and a 95% crossed-cluster bootstrap interval of 4.83–12.71% EER. The original notebook printed 8.91% EER for the same named tuned configuration. The original score vector and trained UBM were unavailable, and the exact source of the difference is unresolved. The development split informed original model selection.

![Development ROC, DET and score distributions](figures/development_curves.png)

![Noise and enrollment experiment results](figures/noise_and_enrollment.png)

See [the experiment report](docs/experiments.md) for paired differences, historical ablations and limitations.

## Setup

Use Python 3.12 and a site-appropriate PyTorch and torchaudio installation. The CPU run used Python 3.12.16, PyTorch 2.15.0+cpu, torchaudio 2.11.1+cpu and NumPy 2.3.5.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Obtain the dataset through authorized course or competition access. Extract the archive so that `data/ML/` contains `audio/`, `background.csv`, `dev_enrol.csv`, `dev_trials.csv`, `eval_enrol.csv`, `eval_trials.csv` and `sample_submission.csv`. The runner uses the provided mono 16-bit PCM WAV layout. The two enrollment splits each have three indexed clips per enrolled speaker. There are 1,824 labeled development trials and 3,524 unlabeled evaluation trials.

## Reproduce

Run from the project root.

```bash
python -m unittest discover -s tests -v
python run.py train --data data/ML
python run.py evaluate --data data/ML
python run.py pilot --data data/ML
python run.py experiments --data data/ML
python plots.py --report runs/experiments.json --scores runs/experiments_scores.csv
```

`train` fits on background data only if a compatible UBM is absent. `evaluate` scores the clean baseline from that UBM. `pilot` checks 10 dB noise and finite scores on 12 recordings. `experiments` scores five noise conditions and all three choices at each of one and two enrollment clips. These three modes require a matching UBM. Keep `--out`, runtime settings, training configuration and background audio consistent to reuse it. Fingerprints incorporate the ordered background recordings, model code, training settings and runtime. Per-condition score files and fitted parameters stay under the local output directory.

Open [the research notebook](notebooks/speaker_verification.ipynb) in Jupyter to inspect the report and reproduce selected modes. The default notebook demonstration opens bundled figures and uses synthetic tensors for adaptation, so it needs no audio or checkpoint.

## Documentation

- [Original audit](docs/audit.md) covers data, code, historical outputs and the incomplete ensemble branch.
- [Experiment report](docs/experiments.md) covers controls, metrics, uncertainty and results.
- [Verification report](docs/verification.md) records tests, compute and the comparison with the original.
- [Learning guide](docs/learning.md) explains the mathematics and code.

## Publication

The project comes from undergraduate coursework and an associated Kaggle task. The official rules, dataset license, course policy and starter-code ownership documentation were unavailable during review. The repository contains aggregate results and plots. Publish code only after confirming the applicable terms and permissions. Obtain the audio and metadata separately through authorized access. The experiment does not address voice spoofing, deployment or generalization outside this dataset.
