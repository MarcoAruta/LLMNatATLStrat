import json
import re
import sys


def load_dataset(filepath):
    """Loads the JSON dataset."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: File '{filepath}' not found.")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: Failed to decode JSON. {e}")
        sys.exit(1)


def extract_agents_from_formula(formula):
    """
    Extracts agents from the strategy context <{agents}, k>.
    Assumes format starts with <{agent1, agent2}, ...>
    """
    # TODO: Is it a valid re for general formula?
    match = re.search(r"<\{([^}]+)\}", formula)
    if match:
        # Split by comma and strip whitespace
        return [a.strip() for a in match.group(1).split(',')]
    return []


def extract_propositions_from_formula(formula):
    """
    Extracts potential propositional variables from the formula.
    Removes NATATL syntax, operators, and complexity parts to isolate variables.
    """
    # 1. Remove the Strategy Prefix <{...}, k>
    cleaned = re.sub(r"<\{[^}]+\},\s*\d+>", " ", formula)

    # 2. List of NATATL/Logic keywords and symbols to ignore
    # Includes Temporal operators (G, F, X, U), Boolean operators, and punctuation
    # keywords = {
    #    'G', 'F', 'X', 'U', 'W', 'R', 'A', 'E',  # Temporal
    #    'T', 'True', 'F', 'False',  # Boolean constants
    #    'access_granted', 'biometric_ok'  # (Example placeholders if hardcoded, strictly we parse)
    #}

    # Normalize symbols to spaces (brackets, logic symbols)
    # Keeping alphanumeric and underscores for variable names
    # Removing common logic symbols: ∧ ∨ ¬ → ↔ ( ) ,
    cleaned = re.sub(r"[^a-zA-Z0-9_]", " ", cleaned)

    tokens = cleaned.split()

    # Filter out keywords (Logic operators usually Uppercase, but we be careful)
    # We assume variables are whatever remains that isn't a standard temporal operator
    # TODO: da rivedere con Marco
    logic_ops = {'G', 'F', 'X', 'U', 'A', 'E'}

    variables = []
    for t in tokens:
        # Heuristic: If it's a known logic op, skip. 
        # Also skip numbers (often used in intervals or bounds)
        if t in logic_ops:
            continue
        if t.isdigit():
            continue
        variables.append(t)

    return set(variables)


def verify_entry(entry):
    errors = []

    id = entry['metadata']['id']

    inp = entry.get('input', {})
    out = entry.get('output', {})

    # Extract structural data
    agents_def = inp.get('agents', [])
    actions_def = inp.get('actions', {})
    transitions = inp.get('transitions', [])
    labeling = inp.get('labeling', {})
    formula = inp.get('formula_natatl', "")

    # Extract output data
    k_used = out.get('k_used', 0)
    k_budget = out.get('k_budget', 0)
    k_individual = out.get('k_individual', {})
    complexity_evidence = out.get('complexity_evidence', {})

    # --- 1) Verify Propositional Variables ---
    # Gather all valid atoms defined in the labeling
    valid_atoms = set()
    for state_label in labeling.values():
        valid_atoms.update(state_label)

    formula_vars = extract_propositions_from_formula(formula)

    # Check if vars in formula exist in labeling
    # We exclude 'T' or 'True' which might appear as literals
    unknown_vars = [v for v in formula_vars if v not in valid_atoms and v not in ['T', 'True', 'F', 'False']]

    if unknown_vars:
        errors.append(f"id = {id} - Check 1 Fail: Formula contains variables not declared in labeling: {unknown_vars}")

    # --- 2) Verify Actions in Transitions ---
    for t_idx, trans in enumerate(transitions):
        joint_actions = trans.get('joint', [])

        if len(joint_actions) != len(agents_def):
            errors.append(
                f"id = {id} - Check 2 Fail: Transition {t_idx} action count ({len(joint_actions)}) does not match agent count ({len(agents_def)}).")
            continue

        for i, action in enumerate(joint_actions):
            agent_name = agents_def[i]
            allowed_actions = actions_def.get(agent_name, [])
            if action not in allowed_actions:
                errors.append(
                    f"id = {id} - Check 2 Fail: In transition {t_idx}, agent '{agent_name}' performs invalid action '{action}'. Allowed: {allowed_actions}")

    # --- 3) Verify Agents in Formula ---
    formula_agents = extract_agents_from_formula(formula)
    unknown_agents = [a for a in formula_agents if a not in agents_def]
    if unknown_agents:
        errors.append(f"id = {id} - Check 3 Fail: Formula refers to unknown agents: {unknown_agents}. Defined agents: {agents_def}")

    return errors


def main():
    filepath = 'gold_dataset_1_with_reflexive.json'
    data = load_dataset(filepath)

    print(f"Loaded {len(data)} entries from {filepath}. Starting verification...\n")

    total_errors = 0
    passed_entries = 0

    for i, entry in enumerate(data):
        entry_errors = verify_entry(i, entry)

        if entry_errors:
            print("-----")
            for err in entry_errors:
                print(f"  [x] {err}")
            total_errors += len(entry_errors)
        else:
            passed_entries += 1

    print("\n" + "=" * 30)
    print("Verification Summary")
    print("=" * 30)
    print(f"Total Entries: {len(data)}")
    print(f"Passed:        {passed_entries}")
    print(f"Failed:        {len(data) - passed_entries}")
    print(f"Total Issues:  {total_errors}")

    if total_errors == 0:
        print("\nSUCCESS: Dataset is fully compliant with specifications.")
    else:
        print("\nFAILURE: Errors found in dataset.")


if __name__ == "__main__":
    main()
