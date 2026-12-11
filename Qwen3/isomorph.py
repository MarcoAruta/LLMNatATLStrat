import json
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

def build_mas_graph(mas_data):
    """Crea un MultiDiGraph a partire dalle transizioni del MAS."""
    G = nx.MultiDiGraph()
    # Aggiunge tutti gli stati come nodi
    G.add_nodes_from(mas_data['input']['states'])
    
    # Aggiunge le transizioni come archi diretti
    for t in mas_data['input']['transitions']:
        G.add_edge(t['from'], t['to'])
    return G

def analyze_topological_isomorphism(dataset):
    """Calcola la matrice di isomorfismo e le metriche associate."""
    # Estrae gli ID (usa l'indice come fallback se manca l'ID)
    mas_ids = [mas['metadata'].get('id') for i, mas in enumerate(dataset)]
    n = len(dataset)
    
    # Costruisce i grafi per ogni MAS
    graphs = [build_mas_graph(mas) for mas in dataset]
    
    # Inizializza la matrice degli isomorfismi (N x N)
    iso_matrix = np.zeros((n, n), dtype=int)
    
    # Grafo di supporto per estrarre rapidamente le classi di equivalenza
    equivalence_graph = nx.Graph()
    equivalence_graph.add_nodes_from(mas_ids)
    
    # Computazione della matrice (sfruttando la simmetria per ottimizzare)
    for i in range(n):
        print(i)
        iso_matrix[i, i] = 1 # Un grafo è sempre isomorfo a se stesso
        for j in range(i + 1, n):
            print(j)
            if nx.is_isomorphic(graphs[i], graphs[j]):
                iso_matrix[i, j] = 1
                iso_matrix[j, i] = 1
                equivalence_graph.add_edge(mas_ids[i], mas_ids[j])
                
    # Converte in DataFrame per una manipolazione più semplice
    df_matrix = pd.DataFrame(iso_matrix, index=mas_ids, columns=mas_ids)
    
    # Estrazione delle classi di isomorfismo (componenti connesse)
    iso_classes = list(nx.connected_components(equivalence_graph))
    
    return df_matrix, iso_classes


def print_eda_metrics(dataset, df_matrix, iso_classes):
    total_mas = len(dataset)
    unique_topologies = len(iso_classes)
    compression_ratio = (1 - (unique_topologies / total_mas)) * 100

    class_sizes = [len(c) for c in iso_classes]
    max_class_size = max(class_sizes)

    print("=" * 40)
    print("📊 METRICHE DI EDA TOPOLOGICA")
    print("=" * 40)
    print(f"• Numero totale di MAS nel dataset: {total_mas}")
    print(f"• Strutture topologiche uniche (Classi): {unique_topologies}")
    print(f"• Tasso di Ridondanza Topologica: {compression_ratio:.2f}%")
    print(f"• Dimensione massima di una classe affine: {max_class_size} MAS uguali")
    print(f"• Numero di MAS 'solitari' (topologia unica): {sum(1 for s in class_sizes if s == 1)}")
    print("=" * 40)


def plot_eda_topology(df_matrix, iso_classes):
    # Configurazione della figura con due sotto-grafici
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # 1. Heatmap della Matrice di Isomorfismo
    # Ordiniamo la matrice per raggruppare i sistemi isomorfi vicini ed evidenziare i blocchi
    ordered_ids = []
    for c in sorted(iso_classes, key=len, reverse=True):
        ordered_ids.extend(list(c))
    ordered_matrix = df_matrix.loc[ordered_ids, ordered_ids]

    sns.heatmap(ordered_matrix, cmap="Blues", cbar=False, linewidths=.5, ax=ax1)
    ax1.set_title("Heatmap di Isomorfismo (Raggruppato per Classi)", fontsize=12, fontweight='bold')
    ax1.set_xlabel("MAS ID")
    ax1.set_ylabel("MAS ID")

    # 2. Distribuzione delle dimensioni delle classi
    class_sizes = sorted([len(c) for c in iso_classes], reverse=True)
    ax2.bar(range(1, len(class_sizes) + 1), class_sizes, color="skyblue", edgecolor="navy")
    ax2.set_title("Size of Isomorphism Classes", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Topological Class Index")
    ax2.set_ylabel("Number of MASes in the Class")
    ax2.set_xticks(range(1, len(class_sizes) + 1, 50))

    plt.tight_layout()
    plt.show()


# --------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


def estrai_stringhe_ricorsivamente(nodo):
    """
    Estrae tutte le stringhe contenute in un nodo (dizionario, lista o stringa),
    esplorandolo ricorsivamente in profondità.
    """
    termini = []
    if isinstance(nodo, dict):
        for valore in nodo.values():
            termini.extend(estrai_stringhe_ricorsivamente(valore))
    elif isinstance(nodo, list):
        for elemento in nodo:
            termini.extend(estrai_stringhe_ricorsivamente(elemento))
    elif isinstance(nodo, str):
        if nodo != "idle":
            termini.append(nodo.strip())
    return termini


def cerca_ed_estrai_sezioni(nodo, chiavi_target):
    """
    Naviga il JSON/dizionario ricorsivamente. Se trova una chiave presente in 'chiavi_target',
    estrae tutti i termini al suo interno.
    """
    termini_estratti = []
    if isinstance(nodo, dict):
        for chiave, valore in nodo.items():
            if chiave in chiavi_target:
                # Se troviamo la sezione bersaglio, estraiamo tutto il suo contenuto testuale
                termini_estratti.extend(estrai_stringhe_ricorsivamente(valore))
            else:
                # Altrimenti, continuiamo a cercare in profondità
                termini_estratti.extend(cerca_ed_estrai_sezioni(valore, chiavi_target))
    elif isinstance(nodo, list):
        for elemento in nodo:
            termini_estratti.extend(cerca_ed_estrai_sezioni(elemento, chiavi_target))

    return termini_estratti


def calcola_e_plotta_similarita_mas(mas_list):
    """
    Calcola la similarità semantica di una lista di MAS ed esegue un plot radiale.
    I concetti lessicali vengono estratti ricorsivamente dal campo 'input'.
    """
    print("Caricamento del modello SentenceTransformer...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    testi_concatenati = []
    operatori_estratti = []
    etichette_mas = []

    # Chiavi da intercettare all'interno del campo 'input'
    sezioni_bersaglio = {'agents', 'actions', 'labeling'}
    color_map = {'G': 'blue', 'F': 'green', 'X': 'orange', 'U': 'red', 'Sconosciuto': 'gray'}

    for i, mas in enumerate(mas_list):
        mas_id = mas['metadata']['id']

        # 1. Estrazione ricorsiva dei termini dal campo 'input'
        input_data = mas.get('input', {})
        termini_lessicali = cerca_ed_estrai_sezioni(input_data, sezioni_bersaglio)

        # Concatenazione dei termini trovati
        testo_mas = " ".join(termini_lessicali).strip()

        # Gestione di sicurezza se le sezioni sono vuote
        if not testo_mas:
            testo_mas = "vuoto"

        testi_concatenati.append(testo_mas)

        # 2. Estrazione dell'operatore temporale da formula_natatl
        formula = input_data.get('formula_natatl', '')
        match = re.search(r'([GFXU])\b', formula)
        operatore = match.group(1) if match else 'Sconosciuto'

        operatori_estratti.append(operatore)
        etichette_mas.append("")

    print("Calcolo degli embeddings...")
    embeddings = model.encode(testi_concatenati)

    # 3. Calcolo Centroide e Cosine Similarity
    centroide = np.mean(embeddings, axis=0).reshape(1, -1)
    similarita = cosine_similarity(embeddings, centroide).flatten()

    # 4. Configurazione e Plotting sul Radar Chart
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={'projection': 'polar'})
    angoli = np.linspace(0, 2 * np.pi, len(mas_list), endpoint=False)
    # angoli = similarita

    operatori_unici = set(operatori_estratti)

    for op in operatori_unici:
        indici_op = [i for i, x in enumerate(operatori_estratti) if x == op]
        angoli_op = [angoli[i] for i in indici_op]
        sim_op = [similarita[i] for i in indici_op]

        ax.scatter(angoli_op, sim_op,
                  color=color_map.get(op, 'gray'),
                 s=10,
                 alpha=0.8,
                 label=f"Operator {op}")

        for ang, sim in zip(angoli_op, sim_op):
            ax.plot([ang, ang], [0, sim], color=color_map.get(op, 'gray'), linestyle='--', alpha=0.4)

    # Formattazione
    ax.set_xticks(angoli)
    ax.set_xticklabels(etichette_mas, fontsize=9, )
    ax.set_ylim(min(0.0, min(similarita) - 0.1), 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0 (Centroid)"], color="grey", size=8)

    ax.set_title("Lessical Distribution (Cosine Similarity vs Centroid)", va='bottom')
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), title="Temporal Operators")

    plt.tight_layout()
    plt.show()


with open("dataset.json", 'r') as f:
    dataset = json.load(f)

df_matrix, iso_classes =  analyze_topological_isomorphism(dataset)

# Esegui per stampare
print_eda_metrics(dataset, df_matrix, iso_classes)

# Esegui per mostrare i grafici
# plot_eda_topology(df_matrix, iso_classes)

iso_classes = sorted(iso_classes, key=len, reverse=True)
dataset = {item['metadata']['id']: item for item in dataset}

for ic in iso_classes:
    iso_c = [dataset[id_mas] for id_mas in ic]
    calcola_e_plotta_similarita_mas(iso_c)

a = 0