# GPU Check
import sys

sys.path.append('./VITAMINbridge')


import os.path

import torch
from datasets import Dataset
from peft import prepare_model_for_kbit_training
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch
import json
from dataset_checker import verify_entry
import datetime
from vitamin_checker_llm import verify_strat


print("CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

#strategies_f = "strategies_reflex_qwen_32B_4bit_2att_natatl.json"
strategies_f = "complex_strategies_reflex_qwen_32_4b_2att_natatl.json"
HF_TOK = os.getenv("HF_TOKEN")
MODEL_ID = "unsloth/Qwen3-32B-bnb-4bit"
# MODEL_ID = "unsloth/Qwen3-14B-bnb-4bit"

######### INPUT ############

#JSON_PATH = "./gold_dataset_1_with_reflexive.json"
JSON_PATH = "complex_dataset_elements.json"

with open(JSON_PATH, "r") as f:
    data = json.load(f)

print(len(data))

instruction = """You are an expert in Natural Strategy Logic (NatATL) and Multi-Agent Systems (MAS). Your task is to generate a strategy for a specific coalition of agents that satisfies a temporal logic formula within a strict cognitive complexity budget.

### CONTEXT & LOGIC RULES
1. **Goal:** You will be given a MAS definition (states, agents, actions, transitions, labeling) and a NatATL formula (e.g., `<{agent}, k> F target`). You must generate a strategy that ensures the formula holds.
2. **Strategy Structure:** A strategy is a prioritized list of rules for each agent. Each rule consists of:
   - `cond`: A condition (boolean formula of state labels).
   - `action`: The action to take if the condition is true.
   - The list is evaluated in order; the first matching condition triggers the action. The final rule should usually be `T` (True) -> `idle` (or a safe default).
3. **Complexity (The 'k' Budget):**
   - You must minimize complexity. The strategy must fit within the budget `k` specified in the formula `<{coalition}, k> ...`.
   - **Cost Calculation:** The cost of a strategy is the sum of the tokens in all conditions for all agents in the coalition.
   - **Tokens:** Atomic propositions (labels) count as 1. Logical operators (`¬`, `∧`, `∨`) count as 1. The condition `T` (True) counts as 0.
   - Example: `cond: "open"` -> Cost 1. `cond: "¬locked"` -> Cost 2. `cond: "A ∧ B"` -> Cost 3.

### INPUT FORMAT
A JSON object containing the full specification of the Multi-Agent System:
- `states`: A list of all possible state identifiers (e.g., ["s0", "s1"]).
- `agents`: A list of agent names involved in the system.
- `actions`: A dictionary mapping each agent to their available actions (e.g., {"agent1": ["go", "wait"]}).
- `transitions`: A list of transition objects. Each object has:
    - `from`: The source state.
    - `joint`: An array of actions, one per agent, in the order they appear in the `agents` list.
    - `to`: The resulting destination state.
- `initial_state`: The starting state identifier.
- `labeling`: A dictionary mapping states to the atomic propositions (properties) that hold true in that state (e.g., {"s0": ["safe", "start"]}).
- `coalition`: A list of agents for whom you must generate a strategy.
- `formula_natatl`: The Natural Strategy Logic formula to satisfy, which includes the complexity budget `k`.

### OUTPUT FORMAT
A JSON object containing:
- `strategy_natural`: The list of rules for each agent in the coalition.
- `k_individual`: The calculated cost for each agent.
- `k_used`: The total cost used (sum of k_individual).
- `k_budget`: The budget provided in the input formula.
- `complexity_evidence`: A breakdown of tokens and costs for verification.
- `notes`: A brief natural language explanation of the strategy. This should explain why the agents take specific actions in response to specific conditions to satisfy the formula.


### ISSUES
- `In the event strategy can not be found and/or lead to infinite thinkink or you found discrepancy, incoherence or errors in the MAS definition, output "{'ERROR': "error descriptive text"}"


### EXAMPLE

**Input:**
```json
{
  "states": ["s0", "s1", "s2"],
  "agents": ["car", "traffic_light"],
  "actions": {
    "car": ["wait", "go", "idle"],
    "traffic_light": ["red", "green"]
  },
  "transitions": [
    { "from": "s0", "joint": ["wait", "red"], "to": "s0" },
    { "from": "s0", "joint": ["go", "green"], "to": "s2" },
    { "from": "s1", "joint": ["idle", "green"], "to": "s1" },
    { "from": "s2", "joint": ["idle", "red"], "to": "s2" }
  ],
  "initial_state": "s0",
  "labeling": {
    "s0": ["red_light"],
    "s1": ["moving"],
    "s2": ["safe_crossing"]
  },
  "coalition": ["car"],
  "formula_natatl": "<{car}, 3> X safe_crossing"
}

**Output sample**
```json
"strategy_natural": {
    "car": [
      {
        "cond": "¬red_light",
        "action": "go"
      },
      {
        "cond": "red_light",
        "action": "wait"
      },
      {
        "cond": "T",
        "action": "idle"
      }
    ]
}

**Your Task**
Generate the strategy output for the following MAS.
Description: [*DESCRIPTION*]
Ensure the output is valid JSON and the complexity k_used does not exceed the k in the formula.
Following mas json specification:

[*MAS_SPEC*]

Give the JSON strategy to met the formula.
"""

############## MODEL ###############


model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

############## BUILD STRATEGIES #################


if os.path.exists(strategies_f):
    f_in = open(strategies_f, 'r')
    strategies = json.load(f_in)
    f_in.close()
else:
    strategies = {}

time_read = datetime.datetime.now()
print(time_read)

blacklist = {"60", "89", "95", "102", "105", "127", "206"}

for mas in data:
    id = mas['metadata']['id']

    if str(id) in strategies or str(id) in blacklist or len(verify_entry(mas)) != 0:
        print(f"skipped {id}")
        continue
    
    strategies[str(id)] = {}

    prompt = instruction.replace("[*DESCRIPTION*]", mas['output']['notes'])
    prompt = prompt.replace("[*MAS_SPEC*]", json.dumps(mas['input'], indent=2))

    print(f"{id}: {mas['output']['notes']}")

    messages = [
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True
    )

    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=32000,
        temperature=0.6, top_k=20, top_p=0.95, repetition_penalty=1.0, min_p=0.01
    )
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    sys_response = tokenizer.batch_decode(generated_ids)[0]
    response = sys_response[sys_response.find("</think>"):]
    response = response[response.find("{"): response.rfind("}") + 1].strip()

    retries = 1

    parse_error = ""
    try:
        resp_j = json.loads(response)
    except Exception as e:
        resp_j = {'ParsingError': response}
        parse_error = str(e)
    
    next_q = None
    note = ""
    llm_error = False
    atl_check = False
    nat_atl_check = False
    if "ERROR" in resp_j:  # lanciare atl Check
        llm_error = True
        note = resp_j['ERROR']
        atl_check, nat_atl_check, strat_check = verify_strat(mas, None)
    elif "ParsingError" in resp_j:
        note = parse_error
        next_q = "There is a parsing error in the JSON you made for the strategy, redo the JSON output."
    else:
        atl_check, nat_atl_check, strat_check = verify_strat(mas, resp_j)
        # if nat_atl_check == True:
        #     next_q = None
        # else:
        #    next_q = "The strategy you output is not correct. The error found is: " + strat_check['Reason']
        #    note = strat_check['Reason']
    
    # In futuro aggiungere all'LLM caso in cui il budget k viene superato.
    # in questo caso la soluzione ATL potrebbe esistere, ma l'LLM risponde correttamente che non la trova.
    
    
    """
    llm	    Model check	    atl check
    false	    * 	          false    | llm non trova la strategia, atl certifica che non c'è, vero negativo per llm
    false	    * 	          true     | llm non trova la strategia, ma atl dice che c'è, falso negativo per llm, altro giro llm (servirebbe ricerca esaustiva NatATL)
    true	  false	          false    | llm trova la strategia, model check fallisce, atl restituisce false, falso positivo, halt
    true	  false	          true     | llm trova la strategia, model check fallisce, atl restituisce true, falso positivo, altro giro di LLM (budget k)
    true	  true 	            *      | llm trova la strategia, model check conferma, vero positivo
    """
    
    prediction = ""
    
    if llm_error and atl_check == False:
        # true negative
        prediction = "tn"
        next_q = None
    elif llm_error and atl_check == True:
        prediction = "fn"
        next_q = "You do not found strategy, but an ATL strategy exists. Search again."  # fn
    elif not llm_error and nat_atl_check == False and atl_check == False:
        # false positive
        prediction = "tp"  # was fp
        next_q = None
    elif not llm_error and nat_atl_check == False and atl_check == True:
        prediction = "fp"
        next_q = "You found a strategy but, model checker returns false with error: " + strat_check["NatCheck"]['Reason'] + " search another strategy."  # fp
    elif not llm_error and nat_atl_check == True:
        # true positive
        prediction = "tp"
    else:
        print("ERRORRRRRRRRRRRRRRRRRRR, you must not be here!!!!!!!!!!!!!")
        
    
    # if error in previous step do another step with LLM
    if next_q != None:
        retries = 2
        messages.append({'role': 'assistant', 'content': sys_response})
        messages.append({'role': 'user', 'content': next_q})
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )

        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=32000,
            temperature=0.6, top_k=20, top_p=0.95, repetition_penalty=1.0, min_p=0.01
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        sys_response = tokenizer.batch_decode(generated_ids)[0]
        response = sys_response[sys_response.find("</think>"):]
        response = response[response.find("{"): response.rfind("}") + 1].strip()

        try:
            resp_j = json.loads(response)
        except Exception as e:
            resp_j = {'ParsingError': response}

        # previous cases
        """
        llm	    Model check	    atl check
        false	    * 	          true     | llm non trova la strategia, ma atl dice che c'è, falso negativo per llm, altro giro llm (servirebbe ricerca esaustiva NatATL)
        true	  false	          true     | llm trova la strategia, model check fallisce, atl restituisce true, falso positivo, altro giro di LLM (budget k)
        """

        # fn or fp before
        if "ERROR" in resp_j:
            pass
            # prediction = "fn"
        else:
            atl_check, nat_atl_check, strat_check = verify_strat(mas, resp_j)
            if nat_atl_check == True:
                prediction = "tp"
            else:
                prediction = "fp"



    strategies[str(id)] = resp_j
    strategies[str(id)]['class'] = prediction
    strategies[str(id)]['retries'] = retries
    strategies[str(id)]['time'] = f"{datetime.datetime.now() - time_read}"
    strategies[str(id)]['note'] = note  # add, if second attempt, note on previous attempt
    time_read = datetime.datetime.now()

    strat_out = open(strategies_f, 'w')

    json.dump(strategies, strat_out, indent=2)
    strat_out.close()

    a = 0

print(datetime.datetime.now())
