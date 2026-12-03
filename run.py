"""Train once, then score controlled development-set experiments."""

import argparse
import csv
import hashlib
import json
import platform
import random
import time
import wave
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torchaudio

from data import load_protocol
from evaluation import add_noise, metrics, paired_intervals, rates
from model import PhaseFeatureExtractor, PyTorchGMM

ROOT = Path(__file__).resolve().parent


def read_audio(path, sample_rate):
    with wave.open(str(path), "rb") as stream:
        if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (1, sample_rate, 2):
            raise ValueError("Expected mono 16-bit PCM at the configured sample rate.")
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768


def fingerprint(paths, settings):
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for path in paths:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


@torch.no_grad()
def adapt(ubm, features, enrollment, indices, relevance):
    return {
        speaker: ubm.map_adapt(torch.cat([features[fid] for i, fid in records if i in indices]), r=relevance)
        for speaker, records in enrollment.items()
    }


@torch.no_grad()
def score(ubm, models, features, trials, background_scores):
    values = []
    for row in trials:
        fid = row["test_file"]
        target = models[row["claimed_id"]].score_samples(features[fid])
        values.append((target - background_scores[fid]).mean().item())
    return np.asarray(values, dtype=np.float32)


def run(root, config, out, mode, device="cpu", threads=2):
    start = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    audio, background, enrollment, trials = load_protocol(root)
    versions = {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "torchaudio": str(torchaudio.__version__), "numpy": str(np.__version__),
        "device": str(device), "threads": threads,
    }
    training_settings = {k: v for k, v in config.items() if k not in {"noise_db", "bootstrap_draws", "relevance"}}
    key = fingerprint([ROOT / "model.py", Path(__file__), *[audio[f] for f in background]],
                      [training_settings, versions])
    artifact = out / ("ubm-" + key + ".pt")
    extractor = PhaseFeatureExtractor(**config["features"], device=torch.device(device))
    ubm = PyTorchGMM(config["components"], config["covariance"], config["covariance_floor"],
                     device=torch.device(device))

    def extract(fid):
        return extractor(torch.from_numpy(read_audio(audio[fid], extractor.sr)))

    if artifact.exists():
        state = torch.load(artifact, map_location=device, weights_only=True)
        if state.pop("fingerprint") != key:
            raise ValueError("UBM artifact fingerprint mismatch.")
        ubm.weights, ubm.means, ubm.covs = (state[k] for k in ("weights", "means", "covs"))
        ubm._refresh_cache()
        training_seconds = None
        print("Loaded compatible UBM", flush=True)
    else:
        if mode != "train":
            raise FileNotFoundError("Run train first to create the compatible UBM in this output directory.")
        fit_start = time.perf_counter()
        frames = torch.cat([extract(fid) for fid in background])
        if len(frames) > config["max_background_frames"]:
            rng = torch.Generator().manual_seed(config["seed"])
            frames = frames[torch.randperm(len(frames), generator=rng)[:config["max_background_frames"]]]
        ubm.fit(frames, n_iter=config["iterations"], tol=config["tolerance"], seed=config["seed"])
        training_seconds = time.perf_counter() - fit_start
        print(f"Extracted background features and fit UBM in {training_seconds:.1f} s", flush=True)

    if (ubm.means.shape != (ubm.K, extractor.feature_dim)
            or not all(torch.isfinite(p).all() for p in (ubm.weights, ubm.means, ubm.covs))
            or not (ubm.weights > 0).all() or abs(ubm.weights.sum().item() - 1) > 1e-5):
        raise ValueError("Invalid UBM parameters.")
    if training_seconds is not None:
        if not torch.isfinite(ubm.score_samples(frames[:128])).all():
            raise ValueError("Fitted UBM cannot score background frames.")
        temp = artifact.with_suffix(".tmp")
        torch.save(dict(fingerprint=key, weights=ubm.weights, means=ubm.means, covs=ubm.covs), temp)
        temp.replace(artifact)
        del frames

    claims = [row["claimed_id"] for row in trials]
    files = [row["test_file"] for row in trials]
    unique_files = sorted(set(files))
    labels = np.array([int(row["label"]) for row in trials])
    enrol_features = {fid: extract(fid) for records in enrollment.values() for _, fid in records}
    clean = {fid: extract(fid) for fid in unique_files}
    background_clean = {fid: ubm.score_samples(x) for fid, x in clean.items()}
    full = adapt(ubm, enrol_features, enrollment, (0, 1, 2), config["relevance"])
    scores = {"clean": score(ubm, full, clean, trials, background_clean)}
    conditions = {"clean": {"enrollment_clips": 3}}

    if mode in {"pilot", "experiments"}:
        pilot = mode == "pilot"
        if not pilot:
            for count in (1, 2):
                for indices in combinations(range(3), count):
                    name = "enroll_" + "".join(map(str, indices))
                    models = adapt(ubm, enrol_features, enrollment, indices, config["relevance"])
                    scores[name] = score(ubm, models, clean, trials, background_clean)
                    conditions[name] = {"enrollment_clips": count, "indices": list(indices)}
        for snr in ([10] if pilot else config["noise_db"]):
            noisy = {}
            achieved = []
            for fid in (unique_files[:12] if pilot else unique_files):
                waveform = read_audio(audio[fid], extractor.sr)
                seed = int.from_bytes(hashlib.sha256(f"{config['seed']}:{fid}".encode()).digest()[:8], "big")
                mixed, actual = add_noise(waveform, snr, seed)
                noisy[fid] = extractor(torch.from_numpy(mixed))
                achieved.append(actual)
            max_error = max(abs(x - snr) for x in achieved)
            if max_error > 0.01:
                raise ValueError("Achieved SNR is outside tolerance.")
            background_noisy = {fid: ubm.score_samples(x) for fid, x in noisy.items()}
            selected = [row for row in trials if row["test_file"] in noisy] if pilot else trials
            noisy_scores = score(ubm, full, noisy, selected, background_noisy)
            if not np.isfinite(noisy_scores).all():
                raise ValueError("Nonfinite pilot or noise experiment scores.")
            print(f"{snr} dB: {len(noisy)} recordings, max SNR error {max_error:.2g} dB", flush=True)
            if pilot:
                continue
            name = f"noise_{snr}"
            scores[name] = noisy_scores
            conditions[name] = {"snr_db": snr, "enrollment_clips": 3, "max_snr_error_db": max_error}

    if mode == "pilot":
        return

    intervals = paired_intervals(scores, labels, claims, files, config["bootstrap_draws"], config["seed"])
    threshold = metrics(scores["clean"], labels)["threshold"]
    output = []
    for name, values in scores.items():
        row = {"condition": name, **conditions[name], **metrics(values, labels), **intervals[name]}
        row["delta_eer_vs_clean"] = row["eer"] - metrics(scores["clean"], labels)["eer"]
        base_eer = metrics(scores["clean"], labels)["eer"]
        row["relative_eer_change"] = row["delta_eer_vs_clean"] / base_eer if base_eer else None
        row["far_at_clean_threshold"], row["frr_at_clean_threshold"] = rates(values, labels, threshold)
        for cls, label in (("genuine", 1), ("impostor", 0)):
            subset = values[labels == label]
            row[cls + "_mean"] = float(subset.mean())
            row[cls + "_sd"] = float(subset.std(ddof=1))
        output.append(row)

    record = dict(config=config, environment=versions, training_seconds=training_seconds,
                  elapsed_seconds=time.perf_counter() - start, trial_count=len(trials),
                  verification_recordings=len(unique_files), claimed_speakers=len(enrollment),
                  clean_threshold=threshold, ubm_fingerprint=key, results=output)
    (out / (mode + ".json")).write_text(json.dumps(record, indent=2) + "\n")
    with (out / (mode + "_scores.csv")).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["label", *scores])
        writer.writerows(zip(labels, *scores.values()))
    print(f"Saved {len(output)} conditions in {record['elapsed_seconds']:.1f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "evaluate", "pilot", "experiments"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    run(args.data, json.loads(args.config.read_text()), args.out, args.mode, args.device, args.threads)


if __name__ == "__main__":
    main()
