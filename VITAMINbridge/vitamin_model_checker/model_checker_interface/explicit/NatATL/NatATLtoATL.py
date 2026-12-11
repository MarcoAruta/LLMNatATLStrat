import re


def natatl_to_atl(natatl_formula: str) -> str:
    """
    Converte una formula NatATL in ATL rimuovendo il vincolo di complessità.

    Esempi:
      <{1,2,3},5>G(p)              -> <1,2,3>G(p)
      <{swarm_leader},14>F(q)      -> <swarm_leader>F(q)
      <{a, b, c}, 7> X r           -> <a,b,c> X r
    """
    if natatl_formula is None:
        raise ValueError("natatl_formula is None")

    natatl_formula = str(natatl_formula).strip()

    # cattura qualsiasi contenuto tra { e } fino alla virgola del bound
    k_pattern = r'<\{\s*([^}]*)\s*\}\s*,\s*\d+\s*>'

    def replace_match(match):
        coalition = match.group(1).strip()

        # normalizza eventuali spazi dopo le virgole
        coalition_items = [item.strip() for item in coalition.split(",") if item.strip()]
        coalition_norm = ",".join(coalition_items)

        return f"<{coalition_norm}>"

    atl_formula = re.sub(k_pattern, replace_match, natatl_formula)

    return atl_formula


if __name__ == "__main__":
    test_cases = [
        "<{swarm_leader}, 14> G (!battery_low or (F base))",
        "!<{3},2>Fq",
        "<{1,2,3},5>G(r -> p)",
        "<{1},1>X(p ∧ q)",
        "<{robot_arm, conveyor}, 3> F loaded",
    ]

    converted = [natatl_to_atl(tc) for tc in test_cases]

    for i, result in enumerate(converted):
        print(f"NatATL: {test_cases[i]} -> ATL: {result}")