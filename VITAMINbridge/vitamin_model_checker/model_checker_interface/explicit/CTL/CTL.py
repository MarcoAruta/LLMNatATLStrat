from binarytree import Node
from vitamin_model_checker.logics.CTL.parser import verifyCTL, do_parsingCTL
from vitamin_model_checker.models.CGS.CGS import *
import ast

# -------------------------------
# FUNZIONI DI SUPPORTO E UTILITÀ
# -------------------------------

def get_states_prop_holds(cgs, prop):
    """
    Restituisce l'insieme degli stati in cui la proposizione prop è vera.
    """
    states = set()
    prop_matrix = cgs.get_matrix_proposition()
    index = cgs.get_atom_index(prop)
    if index is None:
        return None
    for state, row in enumerate(prop_matrix):
        if row[int(index)] == 1:
            states.add(state)
    return states


def convert_state_set(cgs, state_set):
    """
    Converte un insieme di nomi di stati (es. {"s1", "s2"}) nel corrispondente insieme di indici.
    """
    states = set()
    for elem in state_set:
        position = cgs.get_index_by_state_name(elem)
        states.add(int(position))
    return states


def string_to_set(string):
    """
    Converte una stringa rappresentante un insieme (es. "{'s1', 's2'}") in un set Python.
    Versione sicura: usa ast.literal_eval invece di eval.
    """
    if string == 'set()' or string.strip() == '':
        return set()
    try:
        obj = ast.literal_eval(string)
        return set(obj) if isinstance(obj, (set, list, tuple)) else set()
    except Exception:
        return set()


def build_tree(cgs, tpl):
    """
    Costruisce ricorsivamente l'albero della formula (binary tree).
    Se il nodo è un atomo, sostituisce il nodo con la stringa del set degli stati
    in cui l'atomo è vero.
    """
    if isinstance(tpl, tuple):
        root = Node(tpl[0])
        if len(tpl) > 1:
            left_child = build_tree(cgs, tpl[1])
            if left_child is None:
                return None
            root.left = left_child
            if len(tpl) > 2:
                right_child = build_tree(cgs, tpl[2])
                if right_child is None:
                    return None
                root.right = right_child
    else:
        states = set()
        states_proposition = get_states_prop_holds(cgs, str(tpl))
        if states_proposition is None:
            return None
        for element in states_proposition:
            state_name = str(cgs.get_state_name_by_index(element))
            states.add(state_name)
        root = Node(str(states))
    return root


# ---------------------------------------------------------
# FUNZIONI PER IL CALCOLO DELLE PRE-IMMAGINI (CTL)
# ---------------------------------------------------------

def pre_image_exist(transitions, list_holds_p):
    """
    Pre-immagine esistenziale.
    """
    pre_list = set()
    for state in list(list_holds_p):
        predecessors = {s for (s, t) in transitions if t == state}
        pre_list.update(predecessors)
    return pre_list


def pre_image_all(transitions, states_set, holds_p):
    """
    Pre-immagine universale (AX).
    Per deadlock: AX è vera.
    """
    pre_states = set()
    for state in states_set:
        successors = {t for (s, t) in transitions if s == state}
        if not successors or successors.issubset(holds_p):
            pre_states.add(state)
    return pre_states


def pre_release_A(cgs, holds_phi, holds_psi):
    """
    A(φ R ψ) attraverso il massimo fixpoint.
    """
    all_states = set(cgs.get_states())
    result = holds_psi.copy()
    transitions = cgs.get_edges()
    while True:
        new_result = set()
        for s in all_states:
            if s in holds_psi:
                successors = {t for (s_, t) in transitions if s_ == s}
                if (s in holds_phi) or (not successors) or (successors.issubset(result)):
                    new_result.add(s)
        if new_result == result:
            break
        result = new_result
    return result


# ------------------------------
# FUNZIONE DI RISOLUZIONE DELL'ALBERO
# ------------------------------

def solve_tree(cgs, node):
    """
    Risolve ricorsivamente l'albero della formula in base all'operatore.
    node.value contiene una stringa di set di stati.
    """
    if node.left is not None:
        solve_tree(cgs, node.left)
    if node.right is not None:
        solve_tree(cgs, node.right)

    # OPERATORE UNARIO
    if node.right is None:
        if verifyCTL('NOT', node.value):  # ¬φ
            states = string_to_set(node.left.value)
            ris = set(cgs.get_states()) - states
            node.value = str(ris)

        elif verifyCTL('EXIST', node.value) and verifyCTL('NEXT', node.value):  # EX φ
            states = string_to_set(node.left.value)
            ris = pre_image_exist(cgs.get_edges(), states)
            node.value = str(ris)

        elif verifyCTL('FORALL', node.value) and verifyCTL('NEXT', node.value):  # AX φ
            states = string_to_set(node.left.value)
            ris = pre_image_all(cgs.get_edges(), cgs.get_states(), states)
            node.value = str(ris)

        elif verifyCTL('EXIST', node.value) and verifyCTL('EVENTUALLY', node.value):  # EF φ
            target = string_to_set(node.left.value)
            T = target.copy()
            while True:
                new_T = T.union(pre_image_exist(cgs.get_edges(), T))
                if new_T == T:
                    break
                T = new_T
            node.value = str(T)

        elif verifyCTL('FORALL', node.value) and verifyCTL('EVENTUALLY', node.value):  # AF φ
            not_phi = set(cgs.get_states()) - string_to_set(node.left.value)
            T = set(cgs.get_states())
            while True:
                new_T = not_phi.intersection(pre_image_exist(cgs.get_edges(), T))
                if new_T == T:
                    break
                T = new_T
            node.value = str(set(cgs.get_states()) - T)

        elif verifyCTL('EXIST', node.value) and verifyCTL('GLOBALLY', node.value):  # EG φ
            target = string_to_set(node.left.value)
            T = set(cgs.get_states())
            while True:
                new_T = target.intersection(pre_image_exist(cgs.get_edges(), T))
                if new_T == T:
                    break
                T = new_T
            node.value = str(T)

        elif verifyCTL('FORALL', node.value) and verifyCTL('GLOBALLY', node.value):  # AG φ
            target = set(cgs.get_states()) - string_to_set(node.left.value)
            T = target.copy()
            while True:
                new_T = T.union(pre_image_exist(cgs.get_edges(), T))
                if new_T == T:
                    break
                T = new_T
            node.value = str(set(cgs.get_states()) - T)

        elif verifyCTL('FORALL', node.value) and verifyCTL('RELEASE', node.value):  # A(φ R ψ)
            holds_phi = string_to_set(node.left.value)
            holds_psi = string_to_set(node.right.value) if node.right is not None else set()
            ris = pre_release_A(cgs, holds_phi, holds_psi)
            node.value = str(ris)

    # OPERATORE BINARIO
    if node.left is not None and node.right is not None:
        if verifyCTL('OR', node.value):  # φ ∨ θ
            states1 = string_to_set(node.left.value)
            states2 = string_to_set(node.right.value)
            node.value = str(states1.union(states2))

        elif verifyCTL('AND', node.value):  # φ ∧ θ
            states1 = string_to_set(node.left.value)
            states2 = string_to_set(node.right.value)
            node.value = str(states1.intersection(states2))

        elif verifyCTL('IMPLIES', node.value):  # φ -> θ
            states1 = string_to_set(node.left.value)
            states2 = string_to_set(node.right.value)
            not_states1 = set(cgs.get_states()) - states1
            node.value = str(not_states1.union(states2))

        elif verifyCTL('EXIST', node.value) and verifyCTL('UNTIL', node.value):  # E(φ U ψ)
            states_phi = string_to_set(node.left.value)
            states_psi = string_to_set(node.right.value)
            T = states_psi.copy()
            while True:
                new_T = T.union(states_phi.intersection(pre_image_exist(cgs.get_edges(), T)))
                if new_T == T:
                    break
                T = new_T
            node.value = str(T)


        elif verifyCTL('FORALL', node.value) and verifyCTL('UNTIL', node.value):  # A(φ U ψ)

            states_phi = string_to_set(node.left.value)

            states_psi = string_to_set(node.right.value)

            # Least fixpoint:

            # T0 = ψ

            # T_{i+1} = T_i ∪ (φ ∩ AX(T_i))

            T = states_psi.copy()

            while True:

                new_T = T.union(

                    states_phi.intersection(

                        pre_image_all(cgs.get_edges(), cgs.get_states(), T)

                    )

                )

                if new_T == T:
                    break

                T = new_T

            node.value = str(T)

        elif verifyCTL('EXIST', node.value) and verifyCTL('RELEASE', node.value):  # E(φ R ψ)
            not_states_phi = set(cgs.get_states()) - string_to_set(node.left.value)
            not_states_psi = set(cgs.get_states()) - string_to_set(node.right.value)
            T = not_states_psi.copy()
            while True:
                new_T = T.union(
                    not_states_phi.intersection(not_states_psi).intersection(
                        pre_image_all(cgs.get_edges(), cgs.get_states(), T)
                    )
                )
                if new_T == T:
                    break
                T = new_T
            node.value = str(set(cgs.get_states()) - T)


# -------------------------------------
# FUNZIONE DI MODEL CHECKING (CTL)
# -------------------------------------

def verify_initial_state(initial_state, result_str):
    """
    Verifica se lo stato iniziale è incluso nell'insieme risultante.
    Versione robusta: parse del set e membership reale.
    """
    states = string_to_set(result_str)
    return initial_state in states


def model_checking(cgs, formula, filename):
    """
    CTL model checking "side-effect free": NON muta l'oggetto cgs passato.
    Legge sempre il modello in un CGS locale.
    """
    if not str(formula).strip():
        return {'res': 'Error: formula non inserita', 'initial_state': ''}

    # Usa CGS locale per evitare side effects su 'cgs'
    cgs_local = CGS()
    cgs_local.read_file(filename)

    # --- TEST: bypass parser CTL ---
    res_parsing = do_parsingCTL(formula)

    print("[DBG] CTL final parsing (forced):", res_parsing)
    if res_parsing is None:
        return {'res': "Errore di sintassi nella formula", 'initial_state': ''}

    root = build_tree(cgs_local, res_parsing)
    if root is None:
        return {'res': "Errore di sintassi: l'atomo non esiste", 'initial_state': ''}

    solve_tree(cgs_local, root)

    initial_state = cgs_local.get_initial_state()
    bool_res = verify_initial_state(initial_state, root.value)

    return {
        'res': 'Result: ' + str(root.value),
        'initial_state': 'Initial state ' + str(initial_state) + ": " + str(bool_res)
    }