""" add labels to dataset"""

import json

with open("dataset.json", 'r') as f:
    dataset = json.load(f)

with open("strategies.json", 'r') as f:
    strats = json.load(f)

lab_dataset = {}

for d in dataset:
    s_id = d['metadata']['id']
    lab_dataset[s_id] = d
    if str(s_id) in strats:
        if strats[str(s_id)]['class'] == 'tp':
            lab_dataset[s_id]['label'] = strats[str(s_id)]['strategy_natural']
        elif strats[str(s_id)]['class'] == 'tn':
            lab_dataset[s_id]['label'] = {'strategy_natural': "NO_STRATEGY"}
        elif strats[str(s_id)]['class'] == 'fp':
            lab_dataset[s_id]['label'] = {'strategy_natural': "Rejected Candidate"}
        elif strats[str(s_id)]['class'] == 'fn':
            lab_dataset[s_id]['label'] = {'strategy_natural': "Undecidable Candidate"}
        else:
            print("unclassed sample " + str(s_id))
    else:
        print("unlabeled sample " + str(s_id))

json.dump(lab_dataset, open("dataset_labeled.json", 'w'), indent=4)


