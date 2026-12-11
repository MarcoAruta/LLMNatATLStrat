import json
from dataset_checker import verify_entry
from VITAMINbridge.vitamin_model_checker.model_checker_interface.explicit.NatATL.Memoryless.PrefilterATL.natATLmodelChecking import preprocess_and_verify


def verify_strat(mas, strat):
    id = mas['metadata']['id']

    if len(verify_entry(mas)) != 0:
        return None

    o = open("VITAMINbridge/vitamin_model_checker/model_checker_interface/explicit/NatATL/bridge/exampleinput.json",
             "w")
    o.write(json.dumps(mas))
    o.close()

    o = open("VITAMINbridge/data/exampleinput.json", "w")
    o.write(json.dumps(mas))
    o.close()

    s = open("VITAMINbridge/vitamin_model_checker/model_checker_interface/explicit/NatATL/bridge/examplestrategy.json",
             "w")
    s.write(json.dumps(strat))
    s.close()

    check_strat = True
    if strat is None:
        check_strat = False
        
    check = preprocess_and_verify(mas, check_strat)
    
    atl_check = check['ATLCheck']
    
    nat_atl_check = None
    if check['NatCheck'] is not None:
        nat_atl_check = check['NatCheck']['Satisfiability']
        
    if nat_atl_check is None:
        nat_atl_check = False
    
    return atl_check, nat_atl_check, check
    




if __name__ == "__main__":

    MAS_JSON_PATH = "./gold_dataset_1.json"
    with open(MAS_JSON_PATH, "r") as f:
        mas_data = json.load(f)
    
    STRAT_JSON_PATH = "./strategies_reflex_qwen_32B_4bit.json"
    with open(STRAT_JSON_PATH, "r") as f:
        strat_data = json.load(f)

    report = {}
    
    for mas in mas_data:
        id = mas['metadata']['id']

        if len(verify_entry(mas)) != 0:
            print(f"skipped {id}")
            continue
        
        strat = strat_data[str(id)]
        
        rep = verify_strat(mas, strat)
        if rep is not None:
            report[id] = rep
        
    
    f = open("report_reflex_qwen_32B_4bit.jon", "w")
    json.dump(report, f, indent=4)
    f.close()
    
    a = 0
