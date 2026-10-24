# Generated training inputs

The four JSONL datasets are generated locally and are not committed. Recreate them from the repository root with `python3 -B -m src.t030.synth`; validate with `python3 -B -m src.t030.synth --check`. The frozen data hashes are in `research/results/T030/freeze.json` and the exact renderer/font/image provenance is in `research/results/T030/synthetic_manifest.json`.

The original run used system Python with Pillow 9.0.1. Training and inference used `/home/yzx/doct/artifacts/envs/mpdoc/bin/python`. Images and adapters live under `/home/yzx/doct/artifacts/T030`.
