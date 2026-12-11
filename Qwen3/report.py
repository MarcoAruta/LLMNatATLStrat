import json
import os

def calcola_metriche_sintesi(dataset_path, strategies_path):
    # Caricamento file
    if not os.path.exists(dataset_path) or not os.path.exists(strategies_path):
        print("Errore: Verificare i percorsi dei file json.")
        return

    with open(dataset_path, 'r') as f:
        dataset_raw = json.load(f)
    # Mappatura dataset per ID per un accesso O(1)
    dataset = {str(item['metadata']['id']): item for item in dataset_raw}

    with open(strategies_path, 'r') as f:
        strategies = json.load(f)

    # Inizializzazione macro-categorie
    # CW = Certified Witness (tp), AU = ATL-Pruned (tn), RC = Rejected Candidate (fp), UF = Unresolved Feasible (fn)
    categorie = {'CW': 0, 'AU': 0, 'RC': 0, 'UF': 0}
    
    # Dettaglio sui tentativi (Retries)
    retry_stats = {
        'shot_1': {'CW': 0, 'RC': 0, 'UF': 0},
        'shot_2': {'CW': 0, 'RC': 0, 'UF': 0} # Qui convergono i casi con retries == 2
    }

    totale_istanze = len(strategies)

    for id_mas, strat_info in strategies.items():
        classe = strat_info.get('class', '').lower()
        retries = strat_info.get('retries', 1)

        # 1. Mappatura tassonomica corretta
        if classe == 'tp':
            cat = 'CW'
            if retries == 1:
                retry_stats['shot_1']['CW'] += 1
            else:
                retry_stats['shot_2']['CW'] += 1
        elif classe == 'tn':
            cat = 'AU'
            # I casi TN sono potati a monte dall'ATL checker, non richiedono retry
        elif classe == 'fp':
            cat = 'RC'
            if retries == 1:
                retry_stats['shot_1']['RC'] += 1
            else:
                retry_stats['shot_2']['RC'] += 1
        elif classe == 'fn':
            cat = 'UF'
            if retries == 1:
                retry_stats['shot_1']['UF'] += 1
            else:
                retry_stats['shot_2']['UF'] += 1
        else:
            continue

        categorie[cat] += 1

    # 2. Calcolo delle metriche robuste del Framework SERF
    cw_tot = categorie['CW']
    au_tot = categorie['AU']
    rc_tot = categorie['RC']
    uf_tot = categorie['UF']
    
    istanze_filtrate_llm = totale_istanze - au_tot
    totale_retry = retry_stats['shot_2']['CW'] + retry_stats['shot_2']['RC'] + retry_stats['shot_2']['UF']

    frr = ((cw_tot + au_tot) / totale_istanze) * 100 if totale_istanze > 0 else 0
    ssr = (cw_tot / (totale_istanze - au_tot)) * 100 if istanze_filtrate_llm > 0 else 0
    vrr = (retry_stats['shot_2']['CW'] / totale_retry) * 100 if totale_retry > 0 else 0

    # 3. Stampa dei Risultati in formato AAAI-compliant
    print("=========================================================")
    print("      SERF REPORT: NEURO-SYMBOLIC SYNTHESIS METRICS      ")
    print("=========================================================\n")
    print(f"Dimensione totale del Benchmark: {totale_istanze}")
    print(f"Distruzione delle istanze:")
    print(f"  - [CW] Certified Witnesses (Strategie Valide): {cw_tot}")
    print(f"  - [AU] ATL-Unsatisfiable (Potate a monte):     {au_tot}")
    print(f"  - [RC] Rejected Candidates (Rifiutate dal MC):  {rc_tot}")
    print(f"  - [UF] Unresolved Feasible (Nessuna strategia): {uf_tot}\n")
    
    print("---------------------------------------------------------")
    print("ANALISI IMPATTO FEEDBACK LOOP (RETRIES)")
    print("---------------------------------------------------------")
    print(f"Primo tentativo (Shot 1) -> Successi (CW): {retry_stats['shot_1']['CW']}")
    print(f"Richiesto secondo tentativo (Shot 2): {totale_retry} istanze")
    print(f"  - Successi al secondo tentativo (CW_retry): {retry_stats['shot_2']['CW']}")
    print(f"  - Fallimenti residui al secondo tentativo:   {retry_stats['shot_2']['RC'] + retry_stats['shot_2']['UF']}\n")

    print("---------------------------------------------------------")
    print("METRICHE FONDAMENTALI DEL FRAMEWORK")
    print("---------------------------------------------------------")
    print(f"1. Framework Resolution Rate (FRR):  {frr:.2f}%  (Capacità di chiusura globale)")
    print(f"2. Synthesis Success Rate (SSR) - REC: {ssr:.2f}%  (Efficacia LLM su spazio ammissibile)")
    print(f"3. Feedback Success Rate (FSR): {vrr:.2f}%  (Efficacia del feedback loop)")
    print("=========================================================")


    print("precision")
    print(cw_tot / (cw_tot + rc_tot))
    print(cw_tot / (totale_istanze - au_tot - uf_tot))

    print("recall")
    print(cw_tot / (cw_tot + uf_tot))
    print(cw_tot / (totale_istanze - au_tot - rc_tot))




# Esecuzione
if __name__ == "__main__":
    calcola_metriche_sintesi("dataset.json", "strategies.json")