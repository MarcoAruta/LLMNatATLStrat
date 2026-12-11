quen3_strat_run.py is the main script, it uses definitions and formulae in gold_dataset_1_reflexive.json
to generate strategies through qwen3. it generate the file strategies_reflex_qwen_32B_4bit_2att_natatl.json.

dataset_checker.py do some sanity check on data.

report.py produce the report seen on the paper

this distribution lacks the Vitamin distribution due to space constraint. We, on request, could made the entire source code available.

in prompts/ we put the text prompt used to generate the use cases on Gemini, the MAS specification on ChatGPT and the strategies on local install of Qwen3

gold_dataset_1_with_reflexive.json is the main dataset with all MAS specifications and NatATL formula.