"""Checks every file in frozen/ against the SHA-256 fingerprints in frozen/MANIFEST.json. Stops with an error if any changed."""
import hashlib
import json
from pathlib import Path

F = Path(__file__).with_name("frozen")
man = json.loads((F / "MANIFEST.json").read_text())
bad = [k for k, h in man["sha256"].items() if hashlib.sha256((F / k).read_bytes()).hexdigest() != h]
if bad:
    raise SystemExit(f"FROZEN MODEL CHANGED: {bad}")
print(f"frozen model unchanged: {len(man['sha256'])} files match, fingerprint {man['model_fingerprint']}")
