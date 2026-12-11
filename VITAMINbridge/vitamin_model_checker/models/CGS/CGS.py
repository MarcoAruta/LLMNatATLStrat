import numpy as np


class CGS:
    def _init_(self):
        # sezioni standard
        self.graph = []
        self.states = []
        self.atomic_propositions = []
        self.matrix_prop = []
        self.initial_state = ""
        self.number_of_agents = 0
        self.actions = []

        # nuove sezioni
        self.resource = 0
        self.actions_costs = []

    def read_file(self, filename: str):
        with open(filename, "r", encoding="utf-8") as f:
            lines = f.readlines()

        # reset
        self.graph = []
        self.states = []
        self.atomic_propositions = []
        self.matrix_prop = []
        self.initial_state = ""
        self.number_of_agents = 0
        self.actions = []
        self.resource = 0
        self.actions_costs = []

        current_section = None
        rows_graph = []
        rows_prop = []

        for raw in lines:
            line = raw.rstrip("\n").strip()
            if not line:
                continue

            # header sezioni
            if line == "Transition":
                current_section = "Transition"
                continue
            elif line == "Unkown_Transition_by":  # (typo nel formato originale: lo manteniamo)
                current_section = "Unknown_Transition_by"
                continue
            elif line == "Name_State":
                current_section = "Name_State"
                continue
            elif line == "Initial_State":
                current_section = "Initial_State"
                continue
            elif line == "Atomic_propositions":
                current_section = "Atomic_propositions"
                continue
            elif line == "Labelling":
                current_section = "Labelling"
                continue
            elif line == "Number_of_agents":
                current_section = "Number_of_agents"
                continue
            elif line == "Resource":
                current_section = "Resource"
                continue
            elif line == "Actions_Costs_from_Transition":
                current_section = "Actions_Costs_from_Transition"
                continue

            # contenuti
            if current_section == "Transition":
                rows_graph.append(line.split())

            elif current_section == "Unknown_Transition_by":
                # al momento ignorata
                pass

            elif current_section == "Name_State":
                self.states = np.array(line.split())

            elif current_section == "Initial_State":
                self.initial_state = line

            elif current_section == "Atomic_propositions":
                self.atomic_propositions = np.array(line.split())

            elif current_section == "Labelling":
                rows_prop.append(line.split())

            elif current_section == "Number_of_agents":
                self.number_of_agents = int(line)

            elif current_section == "Resource":
                self.resource = int(line)

            elif current_section == "Actions_Costs_from_Transition":
                self.actions_costs.append(line.split())

        # costruisco self.graph
        for row in rows_graph:
            new_row = []
            for cell in row:
                if cell == "0":
                    new_row.append(0)
                else:
                    new_row.append(cell)
            self.graph.append(new_row)

        # costruisco matrix_prop
        for row in rows_prop:
            new_row = []
            for cell in row:
                if cell in ("0", "1"):
                    new_row.append(int(cell))
                else:
                    new_row.append(cell)
            self.matrix_prop.append(new_row)

    # --- GETTERS STANDARD ---
    def get_resource(self) -> int:
        return int(self.resource)

    def get_number_of_agents(self) -> int:
        return int(self.number_of_agents)

    def get_graph(self):
        return self.graph

    def get_states(self):
        return [str(s) for s in self.states]

    def get_matrix_proposition(self):
        return self.matrix_prop

    def get_number_of_states(self) -> int:
        return len(self.get_states())

    def get_atomic_prop(self):
        return [str(ap) for ap in self.atomic_propositions]

    def get_initial_state(self):
        return str(self.initial_state)

    # -------------------------------------------------
    # ACTIONS (fix: niente più doppio get_actions)
    # -------------------------------------------------
    def get_actions_list(self):
        return self.actions

    def get_actions_per_agent(self, agents):
        graph_list = self.graph
        actions_per_agent = {f"agent{agent}": [] for agent in agents}

        for row in graph_list:
            for elem in row:
                if elem != 0 and elem != "*":
                    for action in str(elem).split(","):
                        action = action.strip()
                        if not action:
                            continue
                        for agent in agents:
                            idx = agent - 1
                            if idx < len(action) and action[idx] != "I":
                                actions_per_agent[f"agent{agent}"].append(action[idx])

        for agent_key in actions_per_agent:
            actions_per_agent[agent_key] = list(set(actions_per_agent[agent_key]))
        return actions_per_agent

    # alias compatibilità: nel tuo vecchio codice get_actions(agents) era così
    def get_actions(self, agents=None):
        if agents is None:
            return self.get_actions_list()
        return self.get_actions_per_agent(agents)

    def get_number_of_actions(self, agents=None) -> int:
        if agents is None:
            return len(self.get_actions_list())
        ap = self.get_actions_per_agent(agents)
        return sum(len(v) for v in ap.values())

    # --- utility varie ---
    def translate_action_and_state_to_key(self, action_string, state):
        return str(action_string) + ";" + str(state)

    def file_to_string(self, filename):
        with open(filename, "r", encoding="utf-8") as file:
            return file.read()

    def get_atom_index(self, element):
        aps = self.get_atomic_prop()
        try:
            return aps.index(str(element))
        except ValueError:
            return None

    def get_index_by_state_name(self, state):
        state_list = self.get_states()
        try:
            return state_list.index(str(state))
        except ValueError:
            raise ValueError(f"State '{state}' not found in states: {state_list}")

    def get_state_name_by_index(self, index):
        return self.get_states()[int(index)]

    # returns the edges of a graph
    def get_edges(self):
        graph = self.get_graph()
        states = self.get_states()
        edges = []
        for i, row in enumerate(graph):
            for j, element in enumerate(row):
                if element == "*":
                    edges.append((states[i], states[i]))
                elif element != 0:
                    edges.append((states[i], states[j]))
        return edges

    # converts action_string into a list
    def build_list(self, action_string):
        if action_string == "*":
            action_string = "*" * self.get_number_of_agents()
        return str(action_string).split(",")

    # returns a set of agents given a coalition (e.g. "1,2,3")
    def get_agents_from_coalition(self, coalition):
        agents = str(coalition).split(",")
        return set(agents)

    # sort and remove 0 from agents
    def format_agents(self, agents):
        agents = sorted(agents)
        if 0 in agents:
            agents.remove(0)
        agents = {int(x) - 1 for x in agents}
        return agents

    # returns coalition's actions
    def get_coalition_action(self, actions, agents):
        coalition_moves = set()
        result = ""
        agents = self.format_agents(agents)

        if len(agents) == 0:
            for _ in range(0, self.get_number_of_agents()):
                result += "-"
        else:
            for x in actions:
                div = 1
                letter_backup = ""
                count = 1
                j = 0
                for _, letter in enumerate(x):
                    if count == div:
                        if j in agents:
                            result += letter if not letter_backup else letter_backup + letter
                        else:
                            result += "-"
                        j += 1
                        count = 1
                        letter_backup = ""
                    else:
                        letter_backup += letter
                        count += 1
                coalition_moves.add(result)
        return coalition_moves

    def get_base_action(self, action, agents):
        return self.get_coalition_action(set([action]), agents).pop()

    # returns all moves except for those of the considered coalition
    def get_opponent_moves(self, actions, agents):
        other_moves = set()
        agents = self.format_agents(agents)
        for x in actions:
            result = ""
            div = 1
            letter_backup = ""
            count = 1
            j = 0
            for _, letter in enumerate(x):
                if count == div:
                    if j not in agents:
                        result += letter if not letter_backup else letter_backup + letter
                    else:
                        result += "-"
                    j += 1
                    count = 1
                    letter_backup = ""
                else:
                    letter_backup += letter
                    count += 1
            other_moves.add(result)
        return other_moves

    # --- scrittura file con transition matrix aggiornata ---
    def write_updated_file(self, input_filename, modified_graph, output_filename):
        if modified_graph is None:
            raise ValueError("modified_graph is None")

        with open(input_filename, "r", encoding="utf-8") as input_file, open(
            output_filename, "w", encoding="utf-8"
        ) as output_file:
            current_section = None
            matrix_row = 0
            for raw in input_file:
                line = raw.strip()

                if line == "Transition":
                    current_section = "Transition"
                    output_file.write(line + "\n")
                elif current_section == "Transition" and matrix_row < len(modified_graph):
                    output_file.write(" ".join(str(elem) for elem in modified_graph[matrix_row]) + "\n")
                    matrix_row += 1
                elif current_section == "Transition" and matrix_row == len(modified_graph):
                    current_section = None
                    output_file.write("Unkown_Transition_by\n")
                else:
                    output_file.write(line + "\n")

    # label helpers (NatATL)
    def get_label(self, index):
        return f"s{index}"

    def create_label_matrix(self, graph):
        """
        Row-based labels: label della cella (i,j) = stato sorgente i, se la cella contiene una stringa di azioni.
        Coerente col pruning che pota le uscite dagli stati target.
        """
        states = self.get_states()
        label_matrix = []
        for i, row in enumerate(graph):
            src = states[i] if i < len(states) else self.get_label(i)
            label_row = [src if isinstance(elem, str) and elem != "*" else None for elem in row]
            label_matrix.append(label_row)
        return label_matrix

    def matrixParser(self, n):
        for r, row in enumerate(self.graph):
            if all(elem == 0 for elem in row):
                raise ValueError(f"All row elements are 0 (row {r})")

            for c, elem in enumerate(row):
                if elem == 0 or elem == "*":
                    continue

                strings = str(elem).split(",")
                for s in strings:
                    s = s.strip()
                    if len(s) < n:
                        raise ValueError(
                            f"Malformed joint-action '{s}' at ({r},{c}): length {len(s)} < n={n}"
                        )

    # ---- cost/resource helpers (invariati) ----
    def get_action_cost(self, action_letter, agent_index):
        if agent_index < 1 or agent_index > self.number_of_agents:
            raise IndexError("agent_index deve essere tra 1 e Number_of_agents")

        for i, row in enumerate(self.graph):
            for j, cell in enumerate(row):
                if cell != 0 and cell != "*":
                    for joint in str(cell).split(","):
                        joint = joint.strip()
                        if len(joint) >= agent_index and joint[agent_index - 1] == action_letter:
                            entry = self.actions_costs[i][j]
                            return int(entry[agent_index - 1])

        raise ValueError(f"Azione '{action_letter}' non trovata per agente {agent_index}")

    def validate_strategy(self, s_A):
        for idx, agent_strat in enumerate(s_A):
            agent_index = idx + 1
            total_cost = 0
            for _, action_letter in agent_strat.get("condition_action_pairs", []):
                total_cost += self.get_action_cost(action_letter, agent_index)
            if total_cost > self.resource:
                return False
        return True
