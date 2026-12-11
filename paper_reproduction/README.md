# Paper reproduction

`comparative_scaling.tex` is the editable figure from the December camera-ready draft. The CSV files record archived high-bound generation timings and approximate published S4H graph readings; they are not paired timings. `check_platoon.py` independently checks a restricted seven-case subset after deterministic fallback repair. It is not a full witness audit. After preparing `Qwen3/dataset.json` and `Qwen3/strategies.json`, run `python paper_reproduction/check_platoon.py Qwen3` from the repository root.
