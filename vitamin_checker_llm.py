import json
from dataset_checker import verify_entry
from VITAMINbridge.vitamin_model_checker.model_checker_interface.explicit.NatATL.Memoryless.PrefilterATL.natATLmodelChecking import preprocess_and_verify


def verify_strat(mas, strat):
    """
    
    :param mas: definizione del MAS in formato JSON
    :param strat: strategia sintetizzata dallo LLM in formato JSON
    :return: 
    """
    id = mas['metadata']['id']

    # if len(verify_entry(mas)) != 0:
    #    return None

    o = open("../VITAMINbridge/vitamin_model_checker/model_checker_interface/explicit/NatATL/bridge/exampleinput.json",
             "w")
    o.write(json.dumps(mas))
    o.close()

    o = open("../VITAMINbridge/data/exampleinput.json", "w")
    o.write(json.dumps(mas))
    o.close()

    s = open("../VITAMINbridge/vitamin_model_checker/model_checker_interface/explicit/NatATL/bridge/examplestrategy.json",
             "w")
    s.write(json.dumps(strat))
    s.close()

    check_strat = True
    if strat is None:  # controlla la strategia solo se e presente
        check_strat = False
        
    check = preprocess_and_verify(mas, check_strat)  # entrypoint in VITAMIN
    
    atl_check = check['ATLCheck']  # risultato del controllo ATL
    
    nat_atl_check = None
    if check['NatCheck'] is not None:
        nat_atl_check = check['NatCheck']['Satisfiability']  # Risultato del controllo NatATL sulla strategia, se presente
        
    if nat_atl_check is None:
        nat_atl_check = False
    
    return atl_check, nat_atl_check, check  # resituisce lesito ATL, NatATL e la ragione del fallimento se presente.
    


