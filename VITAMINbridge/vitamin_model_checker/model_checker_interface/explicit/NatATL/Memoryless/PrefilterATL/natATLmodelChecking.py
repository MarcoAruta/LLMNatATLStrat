from vitamin_model_checker.model_checker_interface.explicit.NatATL.Memoryless.strategies import initialize, generate_strategies, generate_guarded_action_pairs
from vitamin_model_checker.model_checker_interface.explicit.NatATL.Memoryless.pruning import pruning
from vitamin_model_checker.models.CGS import *
from vitamin_model_checker.logics.ATL.parserATL import do_parsing
from vitamin_model_checker.model_checker_interface.explicit.ATL.ATL import model_checking
import time
import os
from vitamin_model_checker.model_checker_interface.explicit.NatATL.NatATLtoATL import natatl_to_atl
from vitamin_model_checker.model_checker_interface.explicit.NatATL.bridge.jsonToTxt import json_to_tool_txt
from vitamin_model_checker.model_checker_interface.explicit.NatATL.bridge.strategyJsonToTxt import convert_strategy_json_to_txt

import os, json, time
from pathlib import Path

import time, json
from pathlib import Path
import importlib, sys

def _refresh_ply_ctl_hard():
    # Drop CTL lextab/parsetab modules (if loaded)
    sys.modules.pop("vitamin_model_checker.logics.CTL._ctl_lextab", None)
    sys.modules.pop("vitamin_model_checker.logics.CTL._ctl_parsetab", None)

    # Reload CTL parser module so it rebuilds its global lexer/parser objects
    import vitamin_model_checker.logics.CTL.parser as ctl_parser
    importlib.reload(ctl_parser)

import time, json
from pathlib import Path
import importlib
import sys

def _refresh_ply_ctl_hard():
    """
    HARD refresh CTL PLY artifacts:
    - rimuove da sys.modules le tabelle PLY (lextab/parsetab)
    - rimuove anche il submodule parser CTL
    - reimporta e ricarica esplicitamente il modulo CTL.parser
    """
    # 1) elimina le tabelle (se presenti)
    sys.modules.pop("vitamin_model_checker.logics.CTL._ctl_lextab", None)
    sys.modules.pop("vitamin_model_checker.logics.CTL._ctl_parsetab", None)

    # (opzionale ma spesso utile) elimina anche il modulo parser CTL per evitare reuse di global
    ctl_parser_modname = "vitamin_model_checker.logics.CTL.parser"
    sys.modules.pop(ctl_parser_modname, None)

    # 2) forza l'import del MODULO (evita collisioni con attributi chiamati "parser")
    ctl_parser_mod = importlib.import_module(ctl_parser_modname)

    # 3) reload (ora è garantito essere un module)
    importlib.reload(ctl_parser_mod)

    return ctl_parser_mod

# class for atl syntax error
class ATLException(Exception):
    pass
def preprocess_and_verify(model, strat_check):
    start_time = time.time()

    base_bridge = Path(__file__).resolve().parents[2] / "bridge"
    base_bridge.mkdir(parents=True, exist_ok=True)

    # per-run directory
    run_dir = base_bridge / "_runs" / str(int(time.time() * 1000))
    run_dir.mkdir(parents=True, exist_ok=True)

    json_tmp    = run_dir / "exampleinput.json"
    input_txt   = run_dir / "input.txt"
    formula_txt = run_dir / "formula.txt"

    # --- normalize model input ---
    if isinstance(model, (str, Path)):
        raw = Path(model).read_text(encoding="utf-8")
        model_dict = json.loads(raw)
    elif hasattr(model, "getvalue"):
        raw = model.getvalue()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        model_dict = json.loads(raw)
    elif isinstance(model, dict):
        model_dict = model
    else:
        raise TypeError(f"Unsupported model type: {type(model)}")

    if isinstance(model_dict, dict) and "input" in model_dict:
        model_only = {"input": model_dict["input"]}
    else:
        model_only = {"input": model_dict}

    json_tmp.write_text(json.dumps(model_only, ensure_ascii=False, indent=2), encoding="utf-8")

    # build input.txt + formula.txt
    json_to_tool_txt(json_tmp, input_txt, formula_txt)
    formula = formula_txt.read_text(encoding="utf-8").strip()
    print("[DBG] formula_txt =", repr(formula))

    # ATL prefilter
    atlformula = natatl_to_atl(formula)
    print(f"ATL prefilter formula: {atlformula}")

    cgs = CGS()
    cgs.read_file(str(input_txt))

    res_parsing = do_parsing(atlformula, cgs.get_number_of_agents())
    print(res_parsing)

    atl_result = model_checking(atlformula, str(input_txt))
    print(atl_result)

    if "res" in atl_result and atl_result["res"] == "Syntax Error":
        raise ATLException("Syntax Error")

    init_ok = False
    if isinstance(atl_result, dict) and "initial_state" in atl_result:
        v = atl_result["initial_state"]
        if isinstance(v, bool):
            init_ok = v
        elif isinstance(v, str):
            init_ok = ("True" in v)
    elif isinstance(atl_result, bool):
        init_ok = atl_result

    nat_check = None
    res = {}
    if init_ok:
        print("ATL prefilter True on initial state. Avvio NatATL...")

        # >>> HARD refresh CTL prima di NatATL (pruning/model checking CTL)
        _refresh_ply_ctl_hard()
        
        if strat_check:
            nat_check = m_checking(model, run_dir=run_dir)
    else:
        res = {
            "Satisfiability": False,
            "Stage": "ATL-prefilter",
            "Reason": "ATL prefilter UNSAT on initial state"
        }

    res["Elapsed"] = time.time() - start_time
    res["ATLCheck"] = init_ok
    res["NatCheck"] = nat_check
    return res


def m_checking(model, run_dir: Path):
    # tutti i file temporanei in run_dir
    json_tmp     = run_dir / "exampleinput.json"
    input_txt    = run_dir / "input.txt"
    formula_txt  = run_dir / "formula.txt"
    output_path  = run_dir / "output.txt"

    STRATEGY_JSON_NAME = "examplestrategy.json"
    base_bridge = Path(__file__).resolve().parents[2] / "bridge"
    strategy_path = base_bridge / STRATEGY_JSON_NAME  # strategia “fissa” può restare comune

    # --- normalize model input ---
    if isinstance(model, (str, Path)):
        raw = Path(model).read_text(encoding="utf-8")
        model_dict = json.loads(raw)
    elif hasattr(model, "getvalue"):
        raw = model.getvalue()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        model_dict = json.loads(raw)
    elif isinstance(model, dict):
        model_dict = model
    else:
        raise TypeError(f"Unsupported model type: {type(model)}")

    if isinstance(model_dict, dict) and "input" in model_dict:
        model_only = {"input": model_dict["input"]}
    else:
        model_only = {"input": model_dict}

    json_tmp.write_text(json.dumps(model_only, ensure_ascii=False, indent=2), encoding="utf-8")
    json_to_tool_txt(json_tmp, input_txt, formula_txt)

    formula = formula_txt.read_text(encoding="utf-8").strip()

    k, agent_actions, actions_list, atomic_propositions, CTLformula, agents, cgs = initialize(input_txt, formula)
    print("[DBG] CTLformula from initialize =", repr(CTLformula), type(CTLformula))

    # run_dir per i bundle/strategy file (NON in bridge globale)
    strategy_iter = [strategy_path]

    found_solution = False
    last_reason = ""
    result = {}
    attempt = 0

    for given_strategy_path in strategy_iter:
        attempt += 1
        current_agents = bundle_and_convert_strategy(json_tmp, given_strategy_path, run_dir)  # <<< usa run_dir
        print("[DBG] NatATL formula =", formula)
        print("[DBG] CTLformula for pruning =", CTLformula, type(CTLformula))
        ok, reason = pruning(cgs, str(input_txt), agents, CTLformula, current_agents)
        found_solution = ok
        last_reason = reason or last_reason

        if found_solution:
            result = {"Satisfiability": True, "Attempt": attempt, "Winning Strategy per agent": current_agents}
            write_output_file(output_path, result)
            return result

        if attempt >= k:
            break

    result = {"Satisfiability": False, "Complexity Bound": k, "Attempt": attempt}
    if last_reason:
        result["Reason"] = last_reason
    write_output_file(output_path, result)
    return result

def bundle_and_convert_strategy(model_json_path: Path, given_strategy_path: Path, work_dir: Path):
    tmp_bundle_path = work_dir / "_tmp_bundle_with_strategy.json"
    strategy_txt_path = work_dir / "strategy.txt"

    model_bundle = json.loads(model_json_path.read_text(encoding="utf-8"))
    given = json.loads(given_strategy_path.read_text(encoding="utf-8"))

    if isinstance(given, dict) and "strategy_natural" not in given and len(given) == 1:
        only_val = next(iter(given.values()))
        if isinstance(only_val, dict):
            given = only_val

    if "strategy_natural" in given:
        given_strategy_natural = given["strategy_natural"]
    else:
        given_strategy_natural = (given.get("output", {}) or {}).get("strategy_natural", {})

    if "input" not in model_bundle:
        model_bundle = {"input": model_bundle, "output": {}}
    model_bundle.setdefault("output", {})
    model_bundle["output"]["strategy_natural"] = given_strategy_natural

    tmp_bundle_path.write_text(json.dumps(model_bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    current_agents = convert_strategy_json_to_txt(tmp_bundle_path, strategy_txt_path)
    return current_agents



def one_strategy_provider(base_bridge: Path, filename: str):
    yield base_bridge / filename


def write_output_file(output_path: Path, result: dict):
    lines = []

    if result.get("Satisfiability"):
        lines.append("Satisfiable: True")
        if "Attempt" in result:
            lines.append(f"Attempt: {result['Attempt']}")
        if "Winning Strategy per agent" in result:
            lines.append("Winning Strategy per agent:")
            lines.append(str(result["Winning Strategy per agent"]))
    else:
        lines.append("Satisfiable: False")
        if "Complexity Bound" in result:
            lines.append(f"Complexity Bound: {result['Complexity Bound']}")
        if "Attempt" in result:
            lines.append(f"Attempt: {result['Attempt']}")
        if "Reason" in result:
            lines.append("Reason:")
            lines.append(str(result["Reason"]))

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
