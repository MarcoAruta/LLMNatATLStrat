"""Independent check of the seven full-coalition, three-state platoon records.
This is a deterministic postprocessing audit, not a rerun of Qwen or S4H.
The only allowed repairs are replacing an exhaustive final guard with T and
choosing a declared action for an invalid fallback. All original models remain
unchanged. Validity is tested against their original explicit transitions.
"""
import argparse, csv, json, re
from pathlib import Path
from copy import deepcopy

p=argparse.ArgumentParser();p.add_argument('qwen_dir',type=Path);a=p.parse_args()
ds=json.loads((a.qwen_dir/'dataset.json').read_text());logs=json.loads((a.qwen_dir/'strategies.json').read_text())
out=[]; policies={}
for x in ds:
    m=x['input'];id=x['metadata']['id'];rec=logs[str(id)]
    if len(m['states'])!=3 or len(m['agents'])!=4 or set(m['agents'])!=set(m['coalition']) or rec['class']!='tp':continue
    match=re.search(r',\s*(\d+)>\s*F\s+(\w+)\s*$',m['formula_natatl']);assert match
    k=int(match[1]);goal=match[2];states=m['states'];agents=m['agents'];labels=m['labeling'];rules=deepcopy(rec['strategy_natural']);assert set(rules)==set(agents)
    transitions={s:[t for t in m['transitions'] if t['from']==s] for s in states}
    repairs=[]
    def holds(g,s):return g=='T' or g in labels[s]
    for i,ag in enumerate(agents):
        rr=rules[ag];assert rr and all(r['cond']=='T' or any(r['cond'] in labs for labs in labels.values()) for r in rr)
        default_states=[s for s in states if not any(holds(r['cond'],s) for r in rr[:-1])]
        if rr[-1]['cond']!='T':
            assert all(holds(rr[-1]['cond'],s) for s in default_states)
            repairs.append(f'{ag}: final guard {rr[-1]["cond"]} -> T');rr[-1]['cond']='T'
        act=rr[-1]['action'];available=lambda act,s:any(t['joint'][i]==act for t in transitions[s])
        if act not in m['actions'][ag] or not all(available(act,s) for s in default_states):
            new=next(a for a in m['actions'][ag] if all(available(a,s) for s in default_states))
            repairs.append(f'{ag}: fallback {act} -> {new}');rr[-1]['action']=new
        assert all(r['action'] in m['actions'][ag] for r in rr)
    # Full coalition: each selected joint action must have at least one successor.
    succ={}
    for s in states:
        joint=[next(r['action'] for r in rules[ag] if holds(r['cond'],s)) for ag in agents]
        succ[s]={t['to'] for t in transitions[s] if t['joint']==joint}
        assert succ[s],(id,s,joint)
    # All paths eventually reach goal iff the subgraph reachable before goal is acyclic.
    active=set();done=set()
    def all_eventually(s):
        if goal in labels[s]:return True
        if s in active:return False
        if s in done:return True
        active.add(s)
        if not all(all_eventually(t) for t in succ[s]):return False
        active.remove(s);done.add(s);return True
    cost=sum(len(rr)-1 for rr in rules.values());full_cost=cost+len(agents)
    assert cost<=k and full_cost<=k
    assert all_eventually(m['initial_state'])
    t=sum(a*b for a,b in zip(map(float,rec['time_llm'].split(':')),[3600,60,1]))
    out.append([id,k,rec['retries'],t,cost,full_cost,len(repairs),'PASS'])
    policies[str(id)]={'strategy':rules,'repairs':repairs,'successors':{s:sorted(v) for s,v in succ.items()}}
base=Path(__file__).parent
with (base/'platoon_recheck.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['id','requested_k','generation_attempts','first_generation_seconds','core_cost','cost_including_defaults','repair_count','independent_original_model_check']);w.writerows(out)
(base/'platoon_rechecked_policies.json').write_text(json.dumps(policies,indent=2))
print(out)
