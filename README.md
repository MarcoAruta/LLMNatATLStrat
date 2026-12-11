# LLMNatATLStrat

Research implementation accompanying *A Neuro-Symbolic Approach to Strategy Synthesis for Strategic Logics* (AAAI-27).

## Repository layout

- `Qwen3/`: strategy generation, reporting, isomorphism analysis, and label derivation.
- `VITAMINbridge/`: supplied symbolic model checker and bridge, including parsers and example models.
- `historical/`: earlier generation scripts and prompts, retained for provenance (not the recommended entry point). The precursor script refers to a complex dataset file not recovered in the archive.
- `paper_reproduction/`: final editable LaTeX figure, recorded comparison data and restricted independent postprocessing audit.

## Data

Download the companion NatATL Strategy Synthesis Benchmark archive from Kaggle (add the public dataset URL here when available). Extract it separately. The official dataset and archived results are intentionally not duplicated in this repository.

## Reproduce the archived report (no GPU required)

From the repository root, set DATA to the absolute path of the extracted Kaggle directory:

```bash
DATA=/absolute/path/to/kaggle_dataset
cp "$DATA/dataset.json" Qwen3/dataset.json
cp "$DATA/archived_results/strategies.json" Qwen3/strategies.json
(cd Qwen3 && python report.py)
```

The report reproduces original labels, which are not a new certification of the positive outcomes. Use `python label_dataset.py` from `Qwen3/` to regenerate the original annotations.

## Fresh inference

A compatible CUDA-capable Python environment and sufficient GPU memory are required for `unsloth/Qwen3-32B-bnb-4bit`. `requirements.txt` preserves the original environment snapshot; platform-specific adjustments may be needed. Install the appropriate CUDA/PyTorch dependencies for your system. Set an optional `HF_TOKEN` in your environment; never commit credentials.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD:$PWD/VITAMINbridge:${PYTHONPATH:-}"
cd Qwen3
# Keep a separate copy of the archived results before starting a new run.
# The script resumes existing strategies.json; move it aside for fresh inference.
python qwen3_synt_iter.py
```

The source is preserved except for reading authentication from the environment, creating the output directory before writing samples, and removing the credential embedded in the precursor script. The symbolic checking algorithms and original prompts have not been changed. The historical scripts are archived and may require their original configuration. Full CUDA inference and a complete admissibility audit were not performed as part of packaging.

## Licensing

Confirm redistribution permissions with the authors and applicable upstream VITAMIN terms before publishing. No new license is assigned by this preparation. Retain the supplied upstream attribution in `VITAMINbridge/README.md`.
