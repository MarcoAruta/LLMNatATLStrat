Package content.
------------------------

The qwen3_synt_iter.py file contains the core software for generating strategies using Qwen3.
All the synthesis logic is included and interfaces with VITAMIN through a wrapper function in the vitamin_checker_llm.py file.
This contains the verify_strat() function, which is the entry point in VITAMIN.

qwen3_synt_iter.py generates the strategies file in strategies.json. This file contains a dictionary
whose key is the ID of the MAS in the dataset.json data file. Various additional information is stored in the strategies,
used in reporting.
- The "time_llm" field represents the time it took the LLM to generate the strategy.
- The "class" field divides the strategies into "tp", "fp", "tn", and "fn" based on the result of the check with VITAMIN.
- The "retries" field can be 1 or 2 and indicates that a second query was made to the LLM using the feedback from the previous synthesis step.
- The "ERROR" field is optional; it is present if the LLM did not generate a strategy because it does not exist (according to the LLM). In this case, the "note" field
indicates the reason.

The reports.py file takes as input the dataset in the dataset.json file, the file of strategies synthesized by the script
qwen3_synt_iter.py and strategies.json, and generates reports and numerical statistics
used in the article.

The isomorph.py file computes isomorphisms between the MAS and produces the statistics and graphs used in the article,
radar plots and the histogram for the size of the isomorphic classes. Some iso_*.png graphs are included.

The final labeled dataset is present in the dataset_labeled.json file, so for each MAS, the "label" field contains
the strategy that satisfies the formula, or the reason for its absence.
{"strategy_natural": "NO_STRATEGY"} If the strategy does not exist and the LLM correctly answered that it does not exist,
{'strategy_natural': "Rejected Candidate"} The LLM answered that it does exist, but the ATL check failed.
{'strategy_natural': "Undecidable Candidate"} The LLM does not find a strategy, but an ATL exists. Undecidable.

Reproducing results
---------------------------

use requirements.txt to build the Python execution environmnt, put your huggingface token into qwen3_synt_iter.py HF_TOKEN variable.

into qwen3 folder:

run isomorph.py
run qwen3_synt_iter.py - it produce the file strategies.json
run report.py
