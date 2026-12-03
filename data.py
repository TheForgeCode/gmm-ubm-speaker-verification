"""Dataset layout and verification protocol checks."""

import csv
from itertools import combinations
from collections import Counter, defaultdict
from pathlib import Path


def load_protocol(root):
    root = Path(root)
    def read(name):
        with (root / (name + ".csv")).open(newline="") as stream:
            return list(csv.DictReader(stream))

    background = read("background")
    dev_enrollment = read("dev_enrol")
    eval_enrollment = read("eval_enrol")
    dev = read("dev_trials")
    evaluation = read("eval_trials")
    audio = {p.stem: p for p in sorted((root / "audio").glob("*.wav"))}
    tables = [background, dev_enrollment, eval_enrollment, dev, evaluation]
    fields = ["file_id"] * 3 + ["test_file"] * 2
    recordings = [{row[field] for row in table} for table, field in zip(tables, fields)]
    speakers = [{row["speaker_id"] for row in table} for table in tables[:3]]
    if any(a & b for a, b in combinations(recordings, 2)):
        raise ValueError("Recording overlap between protocol partitions.")
    if any(a & b for a, b in combinations(speakers, 2)):
        raise ValueError("Labeled speaker overlap between protocol partitions.")
    if set.union(*recordings) != set(audio):
        raise ValueError("Audio filenames do not match protocol references.")
    if any(len(table) != len(ids) for table, ids in zip(tables[:3], recordings)):
        raise ValueError("Repeated background or enrollment recording.")
    for rows, roster in zip((dev, evaluation), speakers[1:]):
        if (len({r["trial_id"] for r in rows}) != len(rows)
                or len({(r["claimed_id"], r["test_file"]) for r in rows}) != len(rows)
                or {r["claimed_id"] for r in rows} - roster):
            raise ValueError("Invalid trial identity or claim.")
        if set(Counter(r["test_file"] for r in rows).values()) != {4}:
            raise ValueError("Expected four trials per verification recording.")
    if {r["label"] for r in dev} != {"0", "1"}:
        raise ValueError("Development requires both binary labels.")
    if [r["trial_id"] for r in read("sample_submission")] != [r["trial_id"] for r in evaluation]:
        raise ValueError("Submission template does not match evaluation trials.")
    enrollment = defaultdict(list)
    for row in sorted(dev_enrollment, key=lambda r: int(r["enrol_index"])):
        enrollment[row["speaker_id"]].append((int(row["enrol_index"]), row["file_id"]))
    if any([i for i, _ in records] != [0, 1, 2] for records in enrollment.values()):
        raise ValueError("Expected three indexed recordings per development speaker.")
    return audio, [r["file_id"] for r in background], dict(enrollment), dev
