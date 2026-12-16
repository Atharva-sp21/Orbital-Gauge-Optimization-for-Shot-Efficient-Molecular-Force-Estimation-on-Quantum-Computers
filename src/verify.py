"""Recompute a sample of benchmark records and report numerical differences."""

import json
import os
import sys
import tarfile
from pathlib import Path

import numpy as np


def records_directory():
    root = Path(__file__).resolve().parents[1]
    records = Path(os.environ.get("GAUGE_RECORDS", root / "records"))
    archive = root / "records.tar.gz"
    if not records.is_dir() and archive.exists():
        with tarfile.open(archive) as bundle:
            bundle.extractall(root, filter="data")
    records.mkdir(parents=True, exist_ok=True)
    return records


def flat(value, pre=""):
    """Index numeric leaves by their path in a JSON record."""
    if isinstance(value, dict):
        children = value.items()
    elif isinstance(value, list):
        children = enumerate(value)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        return {pre: float(value)}
    else:
        return {}

    numbers = {}
    for key, child in children:
        numbers.update(flat(child, f"{pre}{key}/"))
    return numbers


def compare(old, new):
    expected, actual = flat(old), flat(new)
    differences = [
        abs(value - actual[key]) / max(abs(value), 1e-12)
        for key, value in expected.items()
        if key in actual and not key.startswith("X/")
    ]
    return len(differences), max(differences, default=0.0)


def read_result(path):
    with path.open() as record:
        return json.load(record)["result"]


def report(path, expected, actual):
    count, difference = compare(expected, actual)
    print(f"{path.name}: {count} numbers, largest relative difference {difference:.1e}", flush=True)
    return difference


def verify(records, sample_size):
    import gaugelib

    rng = np.random.default_rng(2026)
    jobs = {
        "main": lambda molecule, seed, geometry: gaugelib.evaluate_geometry_v4(molecule, geometry, seed=seed),
        "practical": lambda molecule, seed, geometry: gaugelib.practical_record(molecule, geometry),
        "pilot2": lambda molecule, seed, geometry: gaugelib.pilot_v5(molecule, geometry, seed=seed),
    }
    worst = 0.0
    for kind, evaluate in jobs.items():
        candidates = []
        for path in sorted(records.glob(f"{kind}_*.json")):
            tag = path.stem.removeprefix(f"{kind}_")
            main_record = records / f"main_{tag}.json"
            if path.name.startswith("practical_stretch") or not main_record.exists():
                continue
            if read_result(main_record)["qubits"] < 16:
                candidates.append(path)
        for path in rng.choice(candidates, size=min(sample_size, len(candidates)), replace=False):
            tag = path.stem.removeprefix(f"{kind}_")
            molecule, seed = tag.rsplit("_", 1)
            geometry = np.array(read_result(records / f"main_{tag}.json")["X"])
            worst = max(worst, report(path, read_result(path), evaluate(molecule, int(seed), geometry)))

    for path in sorted(records.glob("pi_N2_*.json"))[:1]:
        expected = read_result(path)
        actual = gaugelib.pi_orientation_test("N2", np.array(expected["X"]))
        worst = max(worst, report(path, expected, actual))
    print(f"largest relative difference: {worst:.1e}")


if __name__ == "__main__":
    verify(records_directory(), int(sys.argv[1]) if len(sys.argv) > 1 else 4)
