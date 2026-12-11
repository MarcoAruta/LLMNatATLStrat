import json
import graphviz
from textwrap import wrap
from html import escape


def format_strategy(s):
    strategies_text = ""
    for agent in s:
        agent_strat = ""
        strategies_text += f"<br/>Strategy for agent {agent}<br/>"
        for action in s[agent]:
            action_text = json.dumps(action)
            strategies_text += f"{action_text}<br/>"
    
    return strategies_text
    


def draw_mas_chart(mas_json, output_filename='mas_chart'):
    if isinstance(mas_json, str):
        data = json.loads(mas_json)
    else:
        data = mas_json

    dot = graphviz.Digraph(comment='MAS Chart', format='png')
    dot.attr(rankdir='LR')  # Left-to-Right layout usually looks best for logic flows

    for state in data.get('states', []):
        # Get atomic propositions for this state (if any)
        props = data.get('labeling', {}).get(state, [])

        # Format label: "s0\n{prop1, prop2}"
        if props:
            props_str = "{" + ", ".join(props) + "}"
            node_label = f"{state}\n{props_str}"
        else:
            node_label = state

        # Create the node
        dot.node(state, label=node_label, shape='circle')

    init_state = data.get('initial_state')
    if init_state:
        dot.node('start_pointer', shape='point', width='0.01')
        dot.edge('start_pointer', init_state)

    agents = data.get('agents', [])

    for trans in data.get('transitions', []):
        src = trans['from']
        dst = trans['to']
        joint_actions = trans['joint']

        # Verify joint action length matches agent count (optional safety check)
        if len(joint_actions) != len(agents):
            label_text = str(joint_actions)  # Fallback
        else:
            # Create a label like: (wait, red)
            # You can also include agent names like: car:wait, light:red if preferred
            label_text = "(" + ", ".join(joint_actions) + ")"

        dot.edge(src, dst, label=label_text)


        # GENERATE LEGEND 


        # Retrieve formula if present (or use placeholder)
        formula = escape(data.get('formula_natatl', "Not Specified"))
        coalition = data.get('coalition', [])
        id = data.get('id')

        # Create HTML Table for Legend
        # We list agents in order so the user knows (Action1, Action2) -> (Agent1, Agent2)
        agents_str = ", ".join(agents)
        coalition_str = ", ".join(coalition) if coalition else "None"

        nl = "<br/>"  # see format string spec

        legend_html = f"""<
        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
            <TR><TD COLSPAN="2"><B>MAS Legend</B></TD></TR>
            <TR>
                <TD ALIGN="LEFT"><B>Formula:</B></TD>
                <TD ALIGN="LEFT">{formula}</TD>
            </TR>
            <TR>
                <TD ALIGN="LEFT"><B>Coalition:</B></TD>
                <TD ALIGN="LEFT">{coalition_str}</TD>
            </TR>
            <TR>
                <TD ALIGN="LEFT"><B>Agents:</B></TD>
                <TD ALIGN="LEFT">{agents_str}</TD>
            </TR>
            <TR>
                <TD ALIGN="LEFT"><B>ID:</B></TD>
                <TD ALIGN="LEFT">{id}</TD>
            </TR>
            <TR>
                <TD ALIGN="LEFT"><B>Class:</B></TD>
                <TD ALIGN="LEFT">{data['class']}</TD>
            </TR>
            <TR>
                <TD ALIGN="LEFT"><B>Attempts:</B></TD>
                <TD ALIGN="LEFT">{data['retr']}</TD>
            </TR>
            <TR>
                <TD ALIGN="LEFT"><B>Note:</B></TD>
                <TD ALIGN="LEFT">{nl.join(wrap(data['notes'], 50))}</TD>
            </TR>
            <TR>
                <TD ALIGN="LEFT"><B>Strategy:</B></TD>
                <TD ALIGN="LEFT">{data['strategy']}</TD>
            </TR>
        </TABLE>
        >"""

        # Add Legend Node
        # shape='plaintext' makes it look like a table, not a circle/box node
        dot.node('legend', label=legend_html, shape='plaintext', fontname='Courier')

    try:
        output_path = dot.render(f"mas_chart_{id}", view=True)
        print(f"Chart successfully generated at: {output_path}")
    except Exception as e:
        print(f"Error rendering graph: {e}")
        print("Ensure Graphviz binary is installed on your system.")


if __name__ == "__main__":
    MAS_PATH = "./dataset"
    STRAT_PATH = "./Qwen3/strategies.json"

    with open(MAS_PATH, "r") as f:
        data = json.load(f)
    
    with open(STRAT_PATH, "r") as f:
        strats = json.load(f)

    # fp: 6, 8, 9, 13
    # tp: 11

    id = 1523

    mas_input = None
    for d in data:
        if d['metadata']['id'] == id:
            mas_input = d['input']
            mas_input['id'] = id
            mas_input['class'] = strats[str(id)]['class']
            mas_input['retr'] = strats[str(id)]['retries']
            mas_input['notes'] = strats[str(id)]['note'] if 'note' in strats[str(id)] else strats[str(id)]['ERROR']
            mas_input['strategy'] = format_strategy(strats[str(id)]['strategy_natural']) if 'strategy_natural' in strats[str(id)] else "none"
            break

    draw_mas_chart(mas_input)
