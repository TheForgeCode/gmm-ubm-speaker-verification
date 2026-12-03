"""Plot historical ablations and newly computed development results."""

import argparse
import csv
import json
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np

from evaluation import operating_curve


def save(fig, root, name):
    fig.tight_layout()
    fig.savefig(root / (name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def historical(path, root):
    with Path(path).open() as stream:
        rows = list(csv.DictReader(stream))
    groups = list(dict.fromkeys(r["sweep"] for r in rows))
    fig, axes = plt.subplots(3, 2, figsize=(10, 9), layout="constrained")
    for sweep, ax in zip(groups, axes.flat):
        group = [r for r in rows if r["sweep"] == sweep]
        ax.bar([r["setting"] for r in group], [float(r["eer_pct"]) for r in group], color="#336b87")
        ax.set(title=sweep, ylabel="Development EER (%)", ylim=(0, 28))
    fig.suptitle("Historical phase-feature ablations from notebook outputs")
    fig.savefig(root / "historical_ablations.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def experiments(report, score_path, root):
    rows = json.loads(Path(report).read_text())["results"]
    by_name = {r["condition"]: r for r in rows}
    table = np.genfromtxt(score_path, delimiter=",", names=True)
    labels = table["label"]
    fig, (roc, det, dist) = plt.subplots(1, 3, figsize=(13, 4))
    normal = NormalDist()
    def probit(p):
        return [normal.inv_cdf(x) for x in np.clip(p, 0.0001, 0.9999)]

    for name, mark in [("clean", "Clean"), ("noise_10", "10 dB"), ("noise_0", "0 dB")]:
        if name not in by_name:
            continue
        row = by_name[name]
        _, far, frr = operating_curve(table[name], labels)
        roc.plot(far, 1 - frr, label=f"{mark} ({row['auc']:.3f})")
        det.plot(probit(far), probit(frr), label=mark)
        eer_pt = probit([row["eer"]])[0]
        det.scatter(eer_pt, eer_pt, s=16)
    roc.plot([0, 1], [0, 1], ":", color="gray")
    roc.set(title="Development ROC", xlabel="False acceptance rate", ylabel="True acceptance rate")
    roc.legend(title="Condition (AUC)")
    ticks = [.001, .01, .05, .2, .5, .8, .95, .99, .999]
    for axis in (det.xaxis, det.yaxis):
        axis.set_ticks(probit(ticks), [f"{100 * t:g}" for t in ticks])
    det.set(title="Development DET", xlabel="False acceptance (%)", ylabel="False rejection (%)")
    det.legend()
    bins = np.histogram_bin_edges(table["clean"], bins=35)
    for flag, label in [(0, "Impostor"), (1, "Genuine")]:
        dist.hist(table["clean"][labels == flag], bins=bins, density=True, alpha=.55, label=label)
    dist.axvline(by_name["clean"]["threshold"], linestyle="--", color="black", label="Clean threshold")
    dist.set(title="Clean score distributions", xlabel="Mean frame log-likelihood ratio", ylabel="Density")
    dist.legend()
    save(fig, root, "development_curves")
    fig, (noise, enroll) = plt.subplots(1, 2, figsize=(10, 4))
    for index, row in enumerate([r for r in rows if "snr_db" in r]):
        lo, hi = row["eer_ci"]
        noise.vlines(index, 100 * lo, 100 * hi, color="#336b87")
        noise.scatter(index, 100 * row["eer"], color="#336b87")
    ordered = [r for r in rows if "snr_db" in r]
    clean = by_name["clean"]
    noise.axhline(100 * clean["eer"], linestyle="--", color="black", label="Clean EER")
    noise.set_xticks(range(len(ordered)), [str(r["snr_db"]) for r in ordered])
    noise.set(title="Additive Gaussian noise", xlabel="Verification SNR (dB)", ylabel="Development EER (%)")
    noise.legend()
    for count in (1, 2, 3):
        group = [r for r in rows if r.get("enrollment_clips") == count and "snr_db" not in r]
        for index, row in enumerate(group):
            x = count + .15 * (index - (len(group) - 1) / 2)
            lo, hi = row["eer_ci"]
            enroll.vlines(x, 100 * lo, 100 * hi, color="#336b87")
            enroll.scatter(x, 100 * row["eer"], color="#336b87")
    enroll.set(xticks=[1, 2, 3], title="Enrollment index subsets", xlabel="Clips per speaker", ylabel="Development EER (%)")
    save(fig, root, "noise_and_enrollment")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", default="results/historical_ablations.csv")
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("--report")
    parser.add_argument("--scores")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    historical(args.history, args.out)
    if args.report and args.scores:
        experiments(args.report, args.scores, args.out)


if __name__ == "__main__":
    main()
