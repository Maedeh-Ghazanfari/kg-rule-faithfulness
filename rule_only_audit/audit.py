"""One-step Boolean chain-rule audit, independent of any source model.
Canonical query: relation(head, tail); start at tail, return heads.
Rule body is traversal order from tail to head; steps are {rel, direction: in|out}.
No source-model weights, tensors, or checkpoints are read by this module.
"""
from __future__ import annotations
import argparse, collections, csv, gzip, hashlib, json, math, time
from pathlib import Path
import numpy as np
from scipy import sparse

SCHEMA = 'rule-only-audit-v1'

def read_json(p):
    return json.loads(Path(p).read_text())

def write_json(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=2, allow_nan=False))

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def open_text(p, mode='rt'):
    return gzip.open(p, mode, encoding='utf8') if str(p).endswith('.gz') else open(p, mode.replace('t',''), encoding='utf8')

def triples(p):
    with open(p) as f:
        out = [tuple(x.split()) for x in f if x.strip()]
    if any(len(x) != 3 for x in out): raise ValueError(f'{p}: expected head relation tail')
    return out

def examples(p):
    with open(p) as f: rows = list(csv.DictReader(f, delimiter='\t'))
    return [(r['head'],r['relation'],r['tail'],int(r['label'])) for r in rows]

class Graph:
    def __init__(self, facts, entities):
        self.entities = list(entities)
        if len(set(entities)) != len(entities): raise ValueError('duplicate entities')
        self.ent = {e:i for i,e in enumerate(entities)}; self.n = len(entities)
        edges = collections.defaultdict(list)
        for h,r,t in facts:
            edges[r].append((self.ent[h],self.ent[t]))
        self.ops = {}
        for r,pairs in edges.items():
            hh,tt = zip(*pairs)
            # in: from tail to head, out: from head to tail
            m = sparse.csr_matrix((np.ones(len(hh),dtype=bool),(hh,tt)),shape=(self.n,self.n),dtype=bool)
            self.ops[(r,'in')] = m
            self.ops[(r,'out')] = m.T.tocsr()

    def step(self, fr, op):
        m = self.ops.get(op)
        if m is None: return np.zeros(self.n,dtype=bool)
        return np.asarray(m @ fr,dtype=bool).ravel()

class Rule:
    __slots__ = ('id','head','body','weight')
    def __init__(self, rid, head, body, weight):
        self.id,self.head,self.body,self.weight = str(rid),head,tuple(body),float(weight)

def load_rules(p):
    rules=[]; ids=set(); bodies=set()
    with open_text(p) as f:
        for line in f:
            d=json.loads(line); rid=str(d['rule_id']); head=d['head_rel']
            body=tuple((x['rel'],x['direction']) for x in d['body'])
            if rid in ids: raise ValueError('duplicate rule_id '+rid)
            if any(dr not in ('in','out') for _,dr in body): raise ValueError('bad direction')
            if (head,body) in bodies: raise ValueError('duplicate rule body: consolidate explicitly before audit')
            w=float(d['weight'])
            if not math.isfinite(w): raise ValueError('nonfinite confidence')
            ids.add(rid); bodies.add((head,body)); rules.append(Rule(rid,head,body,w))
    return rules

def trie(rules):
    root={}
    for i,r in enumerate(rules):
        node=root
        for op in r.body: node=node.setdefault(op,{})
        node.setdefault(None,[]).append(i)
    return root

def firings(graph, root, start):
    fr=np.zeros(graph.n,dtype=bool); fr[start]=True
    stack=[(root,fr)]
    while stack:
        node,fr=stack.pop()
        for i in node.get(None,[]): yield i,fr
        # A completed shorter rule must NOT stop traversal into longer rules.
        for op,child in node.items():
            if op is None: continue
            new=graph.step(fr,op)
            if new.any(): stack.append((child,new))

def union_vector(graph, root, start):
    v=np.zeros(graph.n,dtype=bool)
    for _,fr in firings(graph,root,start): v |= fr
    return v

def fraction(a,b): return a/b if b else None

def compare_counts(tm,tr,inter,total,bad,nq):
    return {'model_facts':tm,'rule_facts':tr,'intersection':inter,
            'soundness':fraction(inter,tr),'completeness':fraction(inter,tm),
            'jaccard':fraction(inter,tm+tr-inter),
            'binary_agreement':fraction(total-tm-tr+2*inter,total),
            'disagreeing_queries':bad,'n_queries':nq,
            'n_binary_decisions':total,'exact_on_audited_domain':tm==tr==inter}

def load_bundle(p):
    p=Path(p); m=read_json(p/'manifest.json')
    if m['schema'] != SCHEMA: raise ValueError('unsupported schema')
    for name,digest in m['sha256'].items():
        if sha(p/name)!=digest: raise ValueError('bundle hash mismatch: '+name)
    entities=read_json(p/'entities.json'); queries=read_json(p/'queries.json')
    if len(set(map(tuple,queries))) != len(queries): raise ValueError('duplicate queries')
    g=Graph(triples(p/'context.tsv'),entities)
    if any(t not in g.ent for r,t in queries): raise ValueError('unknown tail')
    mat=sparse.load_npz(p/'model_predictions.npz').tocsr().astype(bool)
    if mat.shape!=(len(queries),g.n): raise ValueError('reference shape mismatch')
    return m,g,queries,mat

def group_rules(rules):
    by=collections.defaultdict(list)
    for r in rules: by[r.head].append(r)
    return by

def metrics_for_examples(ex, g, predictions):
    # predictions dict (relation,tail) -> set(head index). No score-based AUC for Boolean OR.
    yy=[]; pp=[]
    for h,r,t,y in ex:
        if (r,t) not in predictions: continue
        yy.append(y); pp.append(g.ent[h] in predictions[(r,t)])
    y=np.asarray(yy,dtype=bool); p=np.asarray(pp,dtype=bool)
    tp=int((y&p).sum()); fp=int((~y&p).sum()); fn=int((y&~p).sum())
    return {'covered_examples':len(y),'total_examples':len(ex),'tp':tp,'fp':fp,'fn':fn,
            'precision':fraction(tp,tp+fp),'recall':fraction(tp,tp+fn),'f1':fraction(2*tp,2*tp+fp+fn)}

def census(g,rules):
    by=group_rules(rules); active_ids=set()
    # Starting from all entities tests existential grounding, without path-count overflow.
    for rs in by.values():
        root=trie(rs); stack=[(root,np.ones(g.n,dtype=bool))]
        while stack:
            node,fr=stack.pop()
            if fr.any(): active_ids.update(rs[i].id for i in node.get(None,[]))
            for op,ch in node.items():
                if op is None: continue
                new=g.step(fr,op)
                if new.any(): stack.append((ch,new))
    return {'total':len(rules),'active_on_context':len(active_ids),'inactive_on_context':len(rules)-len(active_ids),
            'inactive_fraction':fraction(len(rules)-len(active_ids),len(rules)),
            'note':'Context-specific activity. Never use test activity to choose a deployable subset.'}

def evaluate(bundle, rules, out, ks=(1,2,3,5,10,20,50,100,500), examples_path=None,
             greedy=False, pair_cap=2_000_000, witness_cap=2_000_000):
    m,g,queries,ref=load_bundle(bundle)
    by=group_rules(rules); qby=collections.defaultdict(list)
    for j,(r,t) in enumerate(queries): qby[r].append((j,g.ent[t]))
    sums={k:[0,0,0,0,0,0] for k in list(ks)+['full']}
    essentials=set(); rule_query_active=0; witnesses=0; full_facts=0; all_preds={}
    exrows=examples(examples_path) if examples_path else []
    exby=collections.defaultdict(list)
    for h,r,t,y in exrows: exby[(r,t)].append((h,y))
    exstats={k:[0,0,0,0,0] for k in list(ks)+['full']}
    per_rel={}; greedy_rows={}; greedy_keep=[]
    for rel,qs in qby.items():
        rs=by.get(rel,[]); root=trie(rs)
        order=sorted(range(len(rs)),key=lambda i:(-rs[i].weight,rs[i].id))
        ranks=np.empty(len(rs),dtype=int)
        for rank,i in enumerate(order): ranks[i]=rank
        # Greedy stores each rule's supported fact IDs; allocation is guarded.
        support=[set() for _ in rs] if greedy and len(qs)*g.n <= pair_cap else None
        witness_size=0; pair_overflow=False
        ct=[0,0,0,0,0,0]; e_before=len(essentials)
        for qi,(j,start) in enumerate(qs):
            mv=np.zeros(g.n,dtype=bool); mv[ref.getrow(j).indices]=True
            rv=np.zeros(g.n,dtype=bool); count=np.zeros(g.n,dtype=np.uint8); owner=np.full(g.n,-1,dtype=np.int64)
            top={k:np.zeros(g.n,dtype=bool) for k in ks}
            for i,fr in firings(g,root,start):
                idx=np.flatnonzero(fr); nf=len(idx)
                rule_query_active+=1; witnesses+=nf
                fresh=count[idx]==0; owner[idx[fresh]]=i
                count[idx]=np.minimum(count[idx]+1,2)
                rv |= fr
                for k in ks:
                    if ranks[i]<k: top[k] |= fr
                if support is not None:
                    witness_size+=nf
                    if (qi+1)*g.n>pair_cap or witness_size>witness_cap:
                        support=None; pair_overflow=True
                    else: support[i].update((qi*g.n+idx).tolist())
            for i in np.unique(owner[count==1]): essentials.add(rs[int(i)].id)
            all_preds[(rel,g.entities[start])]=set(np.flatnonzero(rv).tolist())
            full_facts+=int(rv.sum())
            for k,v in list(top.items())+[('full',rv)]:
                for h,y in exby.get((rel,g.entities[start]),[]):
                    hi=g.ent[h]; pred=bool(v[hi]); gold=bool(y)
                    exstats[k]=[a+b for a,b in zip(exstats[k],[int(pred and gold),int(pred and not gold),int(not pred and gold),int(pred==mv[hi]),1])]
                vals=[int(mv.sum()),int(v.sum()),int((mv&v).sum()),g.n,int(not np.array_equal(mv,v)),1]
                sums[k]=[a+b for a,b in zip(sums[k],vals)]
                if k=='full': ct=[a+b for a,b in zip(ct,vals)]
        per_rel[rel]=compare_counts(*ct)
        per_rel[rel]['rules']=len(rs); per_rel[rel]['loro_essential']=len(essentials)-e_before
        if greedy:
            if support is None:
                greedy_rows[rel]={'status':'skipped_memory_cap','rules':len(rs)}
            else:
                keep=reverse_delete(support,order,g.n*len(qs))
                kept=[rs[i].id for i in keep]; greedy_keep.extend(kept)
                greedy_rows[rel]={'status':'complete','before':len(rs),'after':len(kept)}
        print(f'audited {rel}: {len(qs)} queries, {len(rs)} rules',flush=True)
    tested=[r for r in rules if r.head in qby]
    lengths=collections.Counter(len(r.body) for r in rules)
    report={'schema':SCHEMA,'source_model':m['source_model'],'reference_manifest':m,
            'audit_code_sha256':sha(__file__),
            'semantics':'one-step Boolean OR; fixed base graph; empty body = equality',
            'undefined_ratios':'null when denominator is zero; exact equality reported separately',
            'size':{'all_rules':len(rules),'audited_head_rules':len(tested),
                    'head_predicates':len(by),'length_histogram':dict(lengths)},
            'baseline':compare_counts(*sums['full']),
            'loro':{'domain':'all candidate heads of the explicitly audited (relation,tail) queries',
                    'rules_of_audited_predicates':len(tested),'essential':len(essentials),
                    'zero_change_fraction':fraction(len(tested)-len(essentials),len(tested)),
                    'rule_fact_witnesses':witnesses,'distinct_derived_facts':full_facts,
                    'average_supporting_rules_per_derived_fact':fraction(witnesses,full_facts),
                    'mean_firing_rules_per_query':fraction(rule_query_active,len(queries)),
                    'warning':'Individual removability is not simultaneous removability.'},
            'context_activity':census(g,rules),'per_predicate':per_rel,
            'topk':{str(k):dict(compare_counts(*sums[k]),retained_rules=sum(min(k,len(rs)) for rs in by.values())) for k in ks},
            'minimum_cardinality':{'identified':False,'indispensable_rules_lower_bound_for_preserving_full_outputs':len(essentials),'full_extraction_is_sufficient_on_domain':compare_counts(*sums['full'])['exact_on_audited_domain'],
                                   'note':'Full pool count is not a minimum. Greedy reverse deletion gives an empirical sufficient upper bound, not an optimum.'}}
    if examples_path:
        report['downstream_boolean_full']=metrics_for_examples(exrows,g,all_preds)
        for k,ct in exstats.items():
            tp,fp,fn,agree,n=ct
            target=report if k=='full' else report['topk'][str(k)]
            target['example_pair_metrics']={'covered_examples':n,'total_examples':len(exrows),'model_agreement':fraction(agree,n),'f1':fraction(2*tp,2*tp+fp+fn)}
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if greedy:
        complete=all(d['status']=='complete' for d in greedy_rows.values())
        report['joint_pruning']={'method':'reverse-delete lowest-confidence first; preserves full-rule outputs on audited queries',
          'status':'complete' if complete else 'incomplete','per_predicate':greedy_rows,
          'kept_audited_head_rules':len(greedy_keep) if complete else None,
          'scope':'oracle diagnostic on this fixed domain; NOT a held-out generalization result or a minimum-size proof',
          'source_faithfulness_preserved':complete and report['baseline']['exact_on_audited_domain']}
        if complete: write_json(out/'greedy_rule_ids.json',greedy_keep)
    write_json(out/'audit.json',report)
    return report

def reverse_delete(support, confidence_order_desc, domain_size):
    count=np.zeros(domain_size,dtype=np.int64)
    for ss in support:
        if ss: count[list(ss)]+=1
    keep=set(range(len(support)))
    for i in reversed(confidence_order_desc):
        ids=list(support[i])
        if not ids or np.all(count[ids]>1):
            keep.remove(i); count[ids]-=1
    return sorted(keep)

def fixpoint(bundle,rules,out,max_iter=10,max_facts=2_000_000,max_seconds=1800):
    """Synchronous closure over all forward head predicates; inverse body ops rebuilt each round.
    Never count observed base facts as rule-derived unless some rule actually derives them.
    Limits are checked between queries; timeout is cooperative, not preemptive.
    """
    m,g,queries,ref=load_bundle(bundle); by=group_rules(rules)
    roots={r:trie(rs) for r,rs in by.items()}
    base=set(triples(Path(bundle)/'context.tsv')); facts=set(base); initial_derived=None
    t0=time.monotonic(); rounds=[]; status='max_iter'; derived=set()
    for it in range(1,max_iter+1):
        g=Graph(facts,g.entities); derived=set(); stopped=False; new_fact_count=0
        for rel,root in roots.items():
            for start in range(g.n):
                for head in np.flatnonzero(union_vector(g,root,start)):
                    fact=(g.entities[int(head)],rel,g.entities[start])
                    if fact not in derived:
                        derived.add(fact)
                        if fact not in facts: new_fact_count+=1
                if len(facts)+new_fact_count>max_facts:
                    status='fact_cap'; stopped=True; break
                if time.monotonic()-t0>max_seconds:
                    status='time_cap'; stopped=True; break
            if stopped: break
        if stopped: break
        if initial_derived is None: initial_derived=set(derived)
        nxt=facts|derived; added=len(nxt)-len(facts)
        rounds.append({'iteration':it,'derived_facts':len(derived),'closure_facts':len(nxt),'new_facts':added})
        print('fixpoint',rounds[-1],flush=True)
        if not added: status='converged'; break
        facts=nxt
    complete=status=='converged'
    result={'status':status,'is_fixpoint':complete,'rounds':rounds,
            'limits':{'max_iter':max_iter,'max_facts':max_facts,'max_seconds':max_seconds},
            'note':'Only converged runs establish T_R^infinity. Base facts excluded from rule-derived comparison.'}
    if complete:
        sums=[0,0,0,0,0,0]
        derived_by_query=collections.defaultdict(set)
        for h,r,t in derived: derived_by_query[(r,t)].add(g.ent[h])
        for j,(rel,tail) in enumerate(queries):
            mv=set(ref.getrow(j).indices.tolist())
            rv=derived_by_query.get((rel,tail),set())
            vals=[len(mv),len(rv),len(mv&rv),g.n,int(mv!=rv),1]
            sums=[a+b for a,b in zip(sums,vals)]
        result.update({'one_step_derived_facts':len(initial_derived),
                       'fixpoint_derived_facts':len(derived),
                       'additional_rule_facts_vs_one_step':len(derived-initial_derived),
                       'fixpoint_vs_source_on_reference_domain':compare_counts(*sums)})
    write_json(out,result); return result

def natural_chain(rule_id, head, path, weight):
    """path describes head->tail traversal: [(relation, 'out'|'in'),...].
    Reverses traversal to canonical tail->head. Must use decoded relation names.
    """
    return {'rule_id':str(rule_id),'head_rel':head,'weight':float(weight),
            'body':[{'rel':r,'direction':{'out':'in','in':'out'}[d]} for r,d in reversed(path)]}

if __name__=='__main__':
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('audit'); a.add_argument('--bundle',required=True); a.add_argument('--rules',required=True); a.add_argument('--out',required=True)
    a.add_argument('--examples'); a.add_argument('--greedy',action='store_true'); a.add_argument('--keep-ids')
    a=sub.add_parser('fixpoint'); a.add_argument('--bundle',required=True); a.add_argument('--rules',required=True); a.add_argument('--out',required=True)
    a.add_argument('--max-iter',type=int,default=10);a.add_argument('--max-facts',type=int,default=2_000_000);a.add_argument('--max-seconds',type=float,default=1800)
    args=ap.parse_args(); rr=load_rules(args.rules)
    if args.cmd=='audit':
        if args.keep_ids:
            ids=set(map(str,read_json(args.keep_ids)))
            if ids-set(r.id for r in rr): raise ValueError('unknown kept rule ids')
            rr=[r for r in rr if r.id in ids]
        evaluate(args.bundle,rr,args.out,examples_path=args.examples,greedy=args.greedy)
    else: fixpoint(args.bundle,rr,args.out,args.max_iter,args.max_facts,args.max_seconds)
