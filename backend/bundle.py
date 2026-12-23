"""The served model: weights, scaler and interval widths, tied to the evaluation that measured it.

A bundle loads only if its protocol hash matches the code, every file matches its recorded
SHA-256, and the evaluation it cites is present and unchanged. Nothing is unpickled.
"""
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
from causal import Scaler
from forecasters import LSTMEnsemble

HERE = Path(__file__).resolve().parent
SERVING = HERE / "serving"
RESULTS = HERE / "evaluation" / "market" / "results.json"


class BundleError(RuntimeError):
    pass


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_evaluation(path, protocol):
    try:
        evaluation = json.loads(Path(path).read_text())
    except FileNotFoundError as error:
        raise BundleError("No evaluation result: run evaluate.py") from error
    if evaluation["protocol_sha256"] != protocol.digest():
        raise BundleError("The evaluation used a different protocol: run evaluate.py again")
    return evaluation


def write_bundle(folder, forecaster, half_widths, trained_through, protocol, results=RESULTS):
    import lstm

    read_evaluation(results, protocol)
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for seed, member in zip(protocol.lstm_seeds, forecaster.members):
        names.append(f"lstm_seed{seed}.keras")
        lstm.save(member, folder / names[-1])
    manifest = {
        "protocol_sha256": protocol.digest(),
        "evaluation_sha256": sha256(results),
        "trained_through": str(trained_through),
        "scaler": forecaster.scaler.to_json(),
        "interval_half_widths": np.asarray(half_widths).tolist(),
        "files": {name: sha256(folder / name) for name in names},
    }
    # Written last, so an interrupted save never leaves a bundle that validates.
    temporary = folder / "bundle.tmp"
    temporary.write_text(json.dumps(manifest, indent=1) + "\n")
    temporary.replace(folder / "bundle.json")


class Bundle:
    def __init__(self, folder, protocol, results=RESULTS):
        import lstm

        try:
            manifest = json.loads((folder / "bundle.json").read_text())
        except FileNotFoundError as error:
            raise BundleError("No trained model: run train.py") from error
        if manifest["protocol_sha256"] != protocol.digest():
            raise BundleError("The model was trained under a different protocol: run train.py")
        self.evaluation = read_evaluation(results, protocol)
        if manifest["evaluation_sha256"] != sha256(results):
            raise BundleError("The model cites a different evaluation result: run train.py")
        for name, digest in manifest["files"].items():
            path = folder / name
            if Path(name).name != name or not path.is_file() or sha256(path) != digest:
                raise BundleError(f"Model file {name} is missing or changed: run train.py")
        self.protocol = protocol
        self.id = sha256(folder / "bundle.json")[:12]
        self.trained_through = date.fromisoformat(manifest["trained_through"])
        self.half_widths = np.array(manifest["interval_half_widths"])
        self.forecaster = LSTMEnsemble()
        self.forecaster.scaler = Scaler.from_json(manifest["scaler"])
        self.forecaster.members = [lstm.load(folder / name) for name in manifest["files"]]

    @property
    def longest_evaluated_age(self):
        """Days between the end of fitting and the last test forecast, over all folds."""
        return max((date.fromisoformat(f["test"][1]) - date.fromisoformat(f["validation"][1])).days
                   for f in self.evaluation["folds"])
