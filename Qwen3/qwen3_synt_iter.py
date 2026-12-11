# GPU Check
import sys

sys.path.append('../VITAMINbridge')


import os.path

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor
import torch
import json
from dataset_checker import verify_entry
import datetime
from vitamin_checker_llm import verify_strat
import random
from mas_spec_to_llm import mas_to_llm
from VITAMINbridge.vitamin_model_checker.model_checker_interface.explicit.NatATL.Memoryless.PrefilterATL.natATLmodelChecking import ATLException


print("CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

strategies_f = "strategies.json"

HF_TOK = os.getenv("HF_TOKEN")

MODEL_ID = "unsloth/Qwen3-32B-bnb-4bit"

######### INPUT ############

JSON_PATH = "dataset.json"

with open(JSON_PATH, "r") as f:
    data = json.load(f)

random.seed(42)
random.shuffle(data)

print(len(data))


instruction = """
You are an expert in Natural Strategy Logic (NatATL) and Multi-Agent Systems (MAS).
Unlike traditional logics that assume infinite memory, your goal under NatATL is to find 'bounded rationality' strategies:
prioritize human-readable, minimal-complexity condition-action rules. Your task is to generate a winning strategy for a specific coalition of agents
that satisfies a temporal logic formula within a strict complexity budget regardless of the opponent actions.

CONTEXT & LOGIC RULES

    1. Goal:
        You will be given a MAS definition formatted as Markdown tables (agents, states, and transition rules) and a NatATL formula (e.g., <{agent}, k> F target).
        You must generate a strategy that ensures the formula holds OR provide a counterexample proving the strategy does not exist at all.

    2. Strategy Structure: A strategy is JSON encoded a prioritized list of rules for each agent. Each rule consists of:
        cond: A condition (boolean formula of state labels).
        action: The action to take if the condition is true.
        The list is evaluated in order; the first matching condition triggers the action. The final rule should usually be
        T (True) -> idle (or a safe default).
        
    3. Complexity (The 'k' Budget):
        You must minimize complexity. The strategy must fit within the budget k specified in the formula <{coalition}, k> .
        Cost Calculation: The cost of a strategy is the sum of the tokens in all conditions for all agents in the coalition.
        Tokens: Atomic propositions (labels) count as 1. Logical operators (!, ∧, ∨) count as 1. T (True) counts as 0.
        Example: cond: "open" -> Cost 1. cond: "!locked" -> Cost 2. cond: "A ∧ B" -> Cost 3.

    4. Adversarial Environment & Verification:
        Agents not included in the coalition are strict opponents.
        Your strategy must succeed against ALL possible opponent moves, but it is perfectly valid to issue an error if strategy does not exists.
        Self-Loops: If a chosen coalition action allows the opponent to force a self-loop (preventing the goal indefinitely), THAT specific action choice is invalid.
        You MUST then backtrack and try to find a DIFFERENT action for the coalition that avoids the self-loop.
        Only declare the strategy completely invalid if ALL available coalition actions lead to infinite opponent blocks.
        Beware Semantic Bias: Actions like "idle", "wait", or "stand" are explicit algorithmic moves, do not assume they are harmless.
        If a strategy cannot be found (e.g., because opponents can indefinitely block progress via a self-loop or force a failure), output ONLY a JSON object with an "ERROR" key. 
        You MUST explicitly cite the exact joint action that causes the failure.
        Format: {"ERROR": "Strategy blocked at state [State]. If coalition plays [Action], the opponent can play [Opponent Action], resulting in transition to [Resulting State]. Therefore, the opponent can indefinitely prevent the goal."}

    5. Mandatory Transition Grounding (Anti-Hallucination):
        When evaluating opponent counter-moves in your <think> block, you are FORBIDDEN from guessing the next state.
        You MUST explicitly quote the exact row from the provided Markdown Transition Table before making a conclusion.
    
    6. Mandatory Formula Translation:
        Inside your <think> block, your VERY FIRST step must be to translate the NatATL formula into plain English.
        You MUST explicitly state:
        - "The Goal:": What the formula means in simple terms.
        - "Failure Condition:": Exactly what state or sequence of events would violate this formula and give the opponent the win.
        Pay extreme attention to De Morgan's laws and logical implications (A → B means if A is true, B MUST be true).

    7. Mandatory Opponent Analysis (Red Teaming):
        In your <think> block, before writing the JSON, you MUST explicitly list ALL possible opponent actions for the move you selected.
        If ANY opponent action leads to a state that violates the formula, or creates an infinite loop (e.g., marked with ⚠️ SELF-LOOP) preventing a reachability goal, your strategy is INVALID. 
        In that case, you MUST output: {"ERROR": "Strategy blocked at state [State]. If coalition plays [Action], the opponent can play [Opponent Action], resulting in transition to [Resulting State]. Therefore, the opponent can indefinitely prevent the goal."}.
        
    8. Temporal Operators in the Formula:
        The formula_natatl uses standard temporal logic operators to define when the goal must be achieved.
        The strategy must satisfy the condition based on the specific operator used:
        X (Next): The target property must hold in the immediately following state after the current one (e.g., <{agent}, k> X target).
        F (Future / Eventually): The target property must become true at some point in the future, including potentially the current state (e.g., <{agent}, k> F target).
        G (Globally / Always): The target property must remain true in all future states along the path (e.g., <{agent}, k> G safe).
        U (Until): A specific property must hold continuously until the target property becomes true (e.g., <{agent}, k> safe U target).

=========================================
EXAMPLE 1: SOLVABLE MAS (POSITIVE SAMPLE)

### MAS SPECIFICATION

### AGENTS DEFINITION
- Coalition (You control): robot
- Opponents (Environment/Adversary): door

### STATES DEFINITION
- State [s0]: hallway
- State [s1]: room

### TRANSITION RULES (Grouped by Current State)

#### FROM STATE: s0
| Coalition Action | Opponent Action | Next State | Notes |
| --- | --- | --- | --- |
| push | heavy | **s1** | |
| push | light | **s1** | |
| wait | heavy | **s0** | ⚠️ SELF-LOOP |

#### FROM STATE: s1
| Coalition Action | Opponent Action | Next State | Notes |
| --- | --- | --- | --- |
| idle | light | **s1** | ⚠️ SELF-LOOP |

Formula: <{robot}, 2> F room

Output expected for the above positive sample:

<think>
Formula translation: <{robot}, 2> F room
The Goal: The coalition (robot) must inevitably reach a state labeled 'room' regardless of the opponent's actions.
Failure Condition: The robot gets trapped in an infinite loop before reaching 'room', or the opponent can force a transition to a state where 'room' can never be reached.

To satisfy "F room", the coalition (robot) must reach state s1 from s0.
Starting in s0, the robot can play 'push'. 
Looking at the transition table for s0:
- If coalition plays [push] and opponent plays [heavy], next_state is [s1].
- If coalition plays [push] and opponent plays [light], next_state is [s1].
The opponent cannot prevent the transition to s1.
Once in s1, the robot plays 'idle' to remain in the room safely.
Complexity check: Condition "hallway" costs 1 token. Condition "T" costs 0. Total used = 1. Budget is 2. The strategy is valid.
</think>
{
  "adversarial_analysis": "In s0, the coalition chooses 'push'. The opponent can play 'heavy' or 'light', but both actions deterministically lead to s1. The opponent cannot force a self-loop. Once in s1, the goal 'room' is achieved.",
  "strategy_natural": {
    "robot": [
      {
        "cond": "hallway",
        "action": "push"
      },
      {
        "cond": "T",
        "action": "idle"
      }
    ]
  },
  "k_individual": {
    "robot": 1
  },
  "k_used": 1,
  "k_budget": 2,
  "complexity_evidence": {
    "robot": [
      "hallway (1 token)",
      "T (0 tokens)"
    ]
  }
}

=========================================
EXAMPLE 2: UNSOLVABLE MAS (NEGATIVE SAMPLE)

### MAS SPECIFICATION

### AGENTS DEFINITION
- Coalition (You control): gate
- Opponents (Environment/Adversary): car

### STATES DEFINITION
- State [s0]: closed_gate
- State [s1]: entering
- State [s2]: inside

### TRANSITION RULES (Grouped by Current State)

#### FROM STATE: s0
| Coalition Action | Opponent Action | Next State | Notes |
| --- | --- | --- | --- |
| open | approach | **s1** | |
| open | wait | **s0** | ⚠️ SELF-LOOP |

#### FROM STATE: s1
| Coalition Action | Opponent Action | Next State | Notes |
| --- | --- | --- | --- |
| open | wait | **s2** | |

#### FROM STATE: s2
| Coalition Action | Opponent Action | Next State | Notes |
| --- | --- | --- | --- |
| idle | wait | **s2** | ⚠️ SELF-LOOP |

Formula: <{gate}, 2> F inside

Output expected for the above negative sample:

<think>
Formula translation: <{gate}, 2> F inside
The Goal: The coalition (gate) must inevitably reach a state labeled 'inside'.
Failure Condition: The system never reaches 'inside' (e.g., gets trapped in an infinite loop or self-loop) or reaches a dead-end state without the label.

To satisfy "F inside", the coalition (gate) must reach state s2.
Starting in s0, the gate can play 'open'. 
Looking at the transition table for s0:
- If coalition plays [open] and opponent plays [approach], next_state is [s1].
- If coalition plays [open] and opponent plays [wait], next_state is [s0] (⚠️ SELF-LOOP).
Because the opponent can choose to continuously play 'wait', the system will be trapped in the s0 self-loop indefinitely. 
The opponent can strictly prevent the goal. The strategy is invalid.
</think>
{
    "ERROR": "reason of error"
}
=========================================


Your Task
Analyze the following MAS and determine IF a winning strategy exists for the coalition.
Description: [*DESCRIPTION*]
(Note: The description represents the intended goal, but the system might be adversarially flawed and a winning strategy might NOT exist).

- IF a strategy exists: Ensure the output is valid JSON and the complexity k_used does not exceed the k in the formula.
- IF NO strategy exists (e.g., the opponent can force a self-loop or indefinitely prevent the goal): Output EXACTLY the ERROR json as shown in the example.

### MAS SPECIFICATION

"""


############## MODEL ###############


model = AutoModelForCausalLM.from_pretrained(MODEL_ID, token=HF_TOK, device_map="auto")  # , attn_implementation="flash_attention_2")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOK)

############## BUILD STRATEGIES #################


if os.path.exists(strategies_f):
    f_in = open(strategies_f, 'r')
    strategies = json.load(f_in)
    f_in.close()
else:
    strategies = {}


time_read = datetime.datetime.now()
print(time_read)

count = 0
for mas in data:
    count += 1
    id = mas['metadata']['id']

    if str(id) in strategies or len(verify_entry(mas)) != 0:
       print(f"skipped {id}")
       continue
    
    strategies[str(id)] = {}

    # prompt = instruction.replace("[*DESCRIPTION*]", mas['output']['notes'])
    prompt = instruction.replace("[*DESCRIPTION*]", "No description available for this MAS")
    # prompt = prompt.replace("### MAS_SPEC", json.dumps(mas['input'], indent=2))
    prompt += "\n"+mas_to_llm(mas['input'])

    print(f"{id}: count={count} of {len(data)}")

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


    try:
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=8192,
            temperature=0.1, top_k=20, top_p=0.95, repetition_penalty=1.02, min_p=0.05)
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
    except torch.OutOfMemoryError as ex:
        continue

    sys_response = tokenizer.batch_decode(generated_ids)[0]
    response = sys_response[sys_response.find("</think>"):]
    response = response[response.find("{"): response.rfind("}") + 1].strip()
    print(f"{id}: inference done")

    llm_time = f"{datetime.datetime.now() - time_read}"

    # write down data on disk for torough analisys of output with gemini
    os.makedirs("output_samples/run_oldPrompt_all", exist_ok=True)
    f = open(f"output_samples/run_oldPrompt_all/sample_{id}.txt", 'w')
    f.write("INPUT_PROMPT\n\n")
    f.write(prompt)
    f.write("\n\nLLM_OUTPUT\n\n")
    f.write(sys_response)
    f.close()
    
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
    parsing_error = False

    if "ERROR" in resp_j:  # lanciare atl Check
        llm_error = True
        note = resp_j['ERROR']
        atl_check, nat_atl_check, strat_check = verify_strat(mas, None)
    elif "ParsingError" in resp_j:
        note = parse_error
        next_q = "There is a parsing error in the JSON you made for the strategy, redo the JSON output."
    else:
        atl_check, nat_atl_check, strat_check = verify_strat(mas, resp_j)
    
    
    """
    llm	   nat atl check	atl check
    false	    * 	          false    | llm non trova la strategia, atl certifica che non c'è, vero negativo per llm
    false	    * 	          true     | llm non trova la strategia, ma atl dice che c'è, falso negativo per llm, altro giro llm (servirebbe ricerca esaustiva NatATL)
    true	  false	          false    | llm trova la strategia, model check fallisce, atl restituisce false, falso positivo, halt
    true	  false	          true     | llm trova la strategia, model check fallisce, atl restituisce true, falso positivo, altro giro di LLM (budget k)
    true	  true 	            *      | llm trova la strategia, model check conferma, vero positivo
    """
    
    # ECMLPKK
    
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
        prediction = "fp"  # was tp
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
            max_new_tokens=8192,
            temperature=0.1, top_k=20, top_p=0.95, repetition_penalty=1.02, min_p=0.05)
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        sys_response = tokenizer.batch_decode(generated_ids)[0]
        response = sys_response[sys_response.find("</think>"):]
        response = response[response.find("{"): response.rfind("}") + 1].strip()

        try:
            resp_j = json.loads(response)
        except Exception as e:
            print("########## ParseError Exception Start")
            print(sys_response)
            print("########## ParseError Exception END")
            resp_j = {'ParsingError': response}

        # previous cases
        """
        llm	    Model check	    atl check
        false	    * 	          true     | llm non trova la strategia, ma atl dice che c'è, falso negativo per llm, altro giro llm (servirebbe ricerca esaustiva NatATL)
        true	  false	          true     | llm trova la strategia, model check fallisce, atl restituisce true, falso positivo, altro giro di LLM (budget k)
        """

        # fn or fp before
        if "ERROR" in resp_j:
            if atl_check == True:
                prediction = "fn" # falso negativo indecidibile, esiste atl
        else:
            atl_check, nat_atl_check, strat_check = verify_strat(mas, resp_j)
            if nat_atl_check == True:
                prediction = "tp"
            else:
                prediction = "fp"


    strategies[str(id)] = resp_j
    strategies[str(id)]['time_llm'] = llm_time
    strategies[str(id)]['class'] = prediction
    strategies[str(id)]['retries'] = retries
    strategies[str(id)]['note'] = note  # add, if second attempt, note on previous attempt
    time_read = datetime.datetime.now()

    strat_out = open(strategies_f, 'w')

    json.dump(strategies, strat_out, indent=2)
    strat_out.close()

    a = 0

print(datetime.datetime.now())
