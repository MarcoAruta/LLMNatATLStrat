from dataset_checker import extract_agents_from_formula
import re


def mas_to_llm(mas_data):
    """
    Converte un dizionario MAS in una stringa compatta formattata in Markdown.
    Estrae la coalizione dalla formula e mappa le azioni dell'array 'joint'
    rispettando l'ordine degli agenti definiti nel MAS.
    """
    output_lines = []

    # 1. ESTRAZIONE AGENTI E INDICI
    all_agents = mas_data.get("agents", [])
    
    formula_string = mas_data['formula_natatl']

    # Estraiamo la coalizione dalla formula NatATL (es. "<{ag1, ag2}, 4> F target")
    # Cerca tutto quello che c'è tra "<{" e "}"
    match = re.search(r'<\{([^}]+)\}', formula_string)
    if match:
        coalition_agents = [ag.strip() for ag in match.group(1).split(',')]
    else:
        coalition_agents = []

    opponent_agents = [a for a in all_agents if a not in coalition_agents]

    # Creiamo le mappe degli indici: ci dicono in quale posizione dell'array "joint"
    # si trovano le azioni dei nostri alleati e in quale quelle degli avversari
    coalition_indices = [i for i, a in enumerate(all_agents) if a in coalition_agents]
    opponent_indices = [i for i, a in enumerate(all_agents) if a in opponent_agents]

    output_lines.append("### AGENTS DEFINITION")
    output_lines.append(f"- Coalition (You control): {', '.join(coalition_agents)}")
    output_lines.append(f"- Opponents (Environment/Adversary): {', '.join(opponent_agents)}\n")

    # 2. STATI E LABELS
    # (Se il tuo JSON include le label per stato, le formatta. Altrimenti elenca solo gli stati)
    output_lines.append("### STATES DEFINITION")
    states_list = mas_data.get("states", [])
    state_labels = mas_data.get("labeling", {})  # Adatta se la tua chiave label si chiama diversamente

    for state in states_list:
        labels = state_labels.get(state, [])
        lbl_str = ", ".join(labels) if labels else "No specific labels"
        output_lines.append(f"- State [{state}]: {lbl_str}")
    output_lines.append("\n")

    # 3. MATRICE DI TRANSIZIONE (Parsing dell'array "joint")
    output_lines.append("### TRANSITION RULES (Grouped by Current State)")

    transitions = mas_data.get("transitions", [])

    # Raggruppiamo le transizioni per stato di partenza ('from')
    transitions_by_state = {}
    for t in transitions:
        src = t.get("from")
        if src not in transitions_by_state:
            transitions_by_state[src] = []
        transitions_by_state[src].append(t)

    for state in sorted(transitions_by_state.keys()):
        output_lines.append(f"\n#### FROM STATE: {state}")

        # Intestazione della tabella Markdown
        headers = ["Coalition Action", "Opponent Action", "Next State", "Notes"]
        output_lines.append(f"| {' | '.join(headers)} |")
        output_lines.append(f"| {' | '.join(['---'] * len(headers))} |")

        for t in transitions_by_state[state]:
            joint_actions = t.get("joint", [])
            dst = t.get("to", "UNKNOWN")

            # Sicurezza: controlliamo che la lunghezza del joint coincida con gli agenti
            if len(joint_actions) != len(all_agents):
                continue

            # Estraiamo le azioni usando gli indici calcolati prima
            c_acts = [joint_actions[i] for i in coalition_indices]
            o_acts = [joint_actions[i] for i in opponent_indices]

            # Formattazione per la lettura (es. "act1" oppure "(act1, act2)")
            c_str = f"({', '.join(c_acts)})" if len(c_acts) > 1 else (c_acts[0] if c_acts else "None")
            o_str = f"({', '.join(o_acts)})" if len(o_acts) > 1 else (o_acts[0] if o_acts else "None")

            # Controllo Self-Loop
            note = "⚠️ SELF-LOOP" if dst == state else ""

            row = f"| {c_str} | {o_str} | **{dst}** | {note} |"
            output_lines.append(row)
    
    output_lines.append(f"\nFormula: {formula_string}\n")

    return "\n".join(output_lines)



