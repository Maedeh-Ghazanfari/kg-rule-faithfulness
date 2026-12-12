"""Graph-specific one-step compression, followed by fresh independent execution.
Requires an exhaustive frozen reference bundle. No neural model is loaded.
Uses v9 trie traversal for support collection; independent verification uses
whole-relation Boolean sparse matrix composition (not the selection supports).
Not a minimum-cardinality solver; all selections here are test-graph oracle diagnostics.
"""
import argparse, collections, json, time
from pathlib import Path
import numpy as np
from scipy import sparse
from audit import (Graph, load_bundle, load_rules, group_rules, trie, firings,
                   reverse_delete, compare_counts, write_json, read_json,
                   open_text, sha, SCHEMA)

def export_rules(path,rules):
    with open_text(path,'wt') as f:
        for r in rules:
            f.write(json.dumps({'rule_id':r.id,'head_rel':r.head,'weight':r.weight,
                   'body':[{'rel':rel,'direction':dr} for rel,dr in r.body]},separators=(',',':'))+'\n')

def active_rules(g,rules):
    found=set()
    for rs in group_rules(rules).values():
        root=trie(rs);stack=[(root,np.ones(g.n,dtype=bool))]
        while stack:
            node,fr=stack.pop()
            found.update(rs[i].id for i in node.get(None,[]))
            for op,ch in node.items():
                if op is None:continue
                out=g.step(fr,op)
                if out.any():stack.append((ch,out))
    return [r for r in rules if r.id in found]

def assert_full(g,queries,rules):
    qby=collections.defaultdict(list)
    for j,(r,t) in enumerate(queries):qby[r].append((j,g.ent[t]))
    wanted=set(range(g.n))
    if any({tail for _,tail in qs}!=wanted or len(qs)!=g.n for qs in qby.values()):
        raise ValueError('Compression experiment requires all tails for every audited head relation')
    if set(r.head for r in rules)-set(qby):raise ValueError('rule head not audited')
    return qby

def matrices_for_rules(g,rs):
    """Reconstruct each rule's all-pairs relation directly from exported bodies.
    Matrix[row=head,col=tail]. Bool sparse multiplication is OR/AND, not path counts.
    Prefix reuse is per predicate only and independent of the trie executor.
    """
    ident=sparse.eye(g.n,format='csr',dtype=bool)
    zero=sparse.csr_matrix((g.n,g.n),dtype=bool)
    cache={():ident}
    def build(body):
        if body not in cache:
            before=build(body[:-1]);op=g.ops.get(body[-1])
            m=zero if op is None or before.nnz==0 else (op @ before).astype(bool).tocsr()
            m.eliminate_zeros();cache[body]=m
        return cache[body]
    for r in rs:yield build(r.body)

def verify_export(bundle,rules_path,out):
    """Fresh load of actual exported rules; no support/deletion state reused."""
    m,g,queries,ref=load_bundle(bundle);rules=load_rules(rules_path)
    qby=assert_full(g,queries,rules);by=group_rules(rules)
    per={};total=[0,0,0,0,0,0]
    for rel,qs in qby.items():
        union=sparse.csr_matrix((g.n,g.n),dtype=bool)
        for mat in matrices_for_rules(g,by.get(rel,[])):union=union.maximum(mat)
        # Reference rows are tail queries; our composed relation rows are heads.
        row_ids=[j for j,start in sorted(qs,key=lambda jt:jt[1])]
        mm=ref[row_ids,:].tocsr();rr=union.T.tocsr()
        inter=int(mm.multiply(rr).nnz);delta=mm!=rr
        bad=int(np.count_nonzero(np.diff(delta.tocsr().indptr)))
        vals=[int(mm.nnz),int(rr.nnz),inter,g.n*g.n,bad,len(qs)]
        total=[a+b for a,b in zip(total,vals)];per[rel]=compare_counts(*vals)
    report={'schema':SCHEMA,'method':'independent Boolean sparse all-pairs composition from freshly reloaded exported rules',
            'rules_file':str(rules_path),'rules_sha256':sha(rules_path),
            'rules':len(rules),'baseline':compare_counts(*total),'per_predicate':per,
            'reference_manifest':m,'verification_code_sha256':sha(__file__),
            'scope':'fixed original context; one-step Boolean OR; exhaustive entity-pair domain'}
    write_json(out,report);return report

def joint_prune(bundle,active,out):
    m,g,queries,ref=load_bundle(bundle);qby=assert_full(g,queries,active)
    by=group_rules(active);out=Path(out);checkpoints=out/'per_predicate';checkpoints.mkdir(parents=True,exist_ok=True)
    keep_ids=set();essential_ids=set();counts=[]
    for rel_idx,(rel,qs) in enumerate(sorted(qby.items())):
        rs=by.get(rel,[]);ck=checkpoints/f'{rel_idx:03d}.json'
        expected=[r.id for r in rs]
        if ck.exists():
            d=read_json(ck)
            if d['relation']!=rel or d['input_rule_ids']!=expected or d['source_rules_sha256']!=sha(out/'rules_active.jsonl.gz'):
                raise ValueError('stale checkpoint; select a fresh output folder')
        else:
            # Each support set contains fact IDs (tail-local-row*n + head).
            support=[set() for r in rs];count=np.zeros(len(qs)*g.n,dtype=np.uint32)
            owner=np.full(len(qs)*g.n,-1,dtype=np.int32)
            trie_root=trie(rs)
            for qi,(j,start) in enumerate(qs):
                for i,fr in firings(g,trie_root,start):
                    ids=qi*g.n+np.flatnonzero(fr)
                    if len(ids):
                        fresh=count[ids]==0;owner[ids[fresh]]=i;count[ids]+=1
                        support[i].update(ids.tolist())
            essential={int(i) for i in np.unique(owner[count==1])}
            order=sorted(range(len(rs)),key=lambda i:(-rs[i].weight,rs[i].id))
            keep=reverse_delete(support,order,len(qs)*g.n)
            check=np.zeros_like(count)
            for i in keep:
                if support[i]:check[list(support[i])]+=1
            if not np.array_equal(count>0,check>0):raise AssertionError('joint deletion lost an output')
            # One-pass reverse deletion is inclusion-minimal: retained rules cannot
            # become removable later, because support counts only decrease.
            minimal=all(bool(support[i]) and np.any(check[list(support[i])]==1) for i in keep)
            if not minimal:raise AssertionError('result not inclusion-minimal')
            d={'relation':rel,'input_rule_ids':expected,'kept_rule_ids':[rs[i].id for i in keep],
               'original_essential_rule_ids':[rs[i].id for i in sorted(essential)],
               'input_active_rules':len(rs),'retained_rules':len(keep),
               'derived_facts':int(np.count_nonzero(count)),'rule_fact_witnesses':int(count.sum()),
               'preserves_full_outputs':True,'inclusion_minimal_on_domain':True,
               'source_rules_sha256':sha(out/'rules_active.jsonl.gz')}
            write_json(ck,d)
        keep_ids.update(d['kept_rule_ids']);essential_ids.update(d['original_essential_rule_ids'])
        counts.append({k:v for k,v in d.items() if k not in ('input_rule_ids','kept_rule_ids','original_essential_rule_ids','source_rules_sha256')})
        print(f'[{rel_idx+1}/{len(qby)}] {rel}: {len(rs)} -> {len(d["kept_rule_ids"])}',flush=True)
    selected=[r for r in active if r.id in keep_ids]
    export_rules(out/'rules_joint_pruned.jsonl.gz',selected)
    write_json(out/'joint_pruned_rule_ids.json',sorted(keep_ids))
    write_json(out/'essential_rule_ids.json',sorted(essential_ids))
    return {'active_rules':len(active),'retained_rules':len(selected),'original_loro_essential':len(essential_ids),
            'per_predicate':counts,'inclusion_minimal':True,'minimum_cardinality_proved':False,
            'method':'reverse-delete lowest-confidence first; ties reversed lexicographic rule ID',
            'scope':'oracle selection on this graph; not held-out generalization or recursive equivalence'}

def run(bundle,rules_path,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    t0=time.monotonic();m,g,queries,ref=load_bundle(bundle);rules=load_rules(rules_path)
    assert_full(g,queries,rules)
    active=active_rules(g,rules)
    export_rules(out/'rules_active.jsonl.gz',active)
    write_json(out/'active_rule_ids.json',[r.id for r in active])
    print('Exported active-only',len(active),'of',len(rules),flush=True)
    av=verify_export(bundle,out/'rules_active.jsonl.gz',out/'active_verification.json')
    if not av['baseline']['exact_on_audited_domain']:
        raise AssertionError('Active-only subset is not faithful to source reference; stopping')
    print('Independent active-only verification PASSED',av['baseline'],flush=True)
    pruning=joint_prune(bundle,active,out)
    pv=verify_export(bundle,out/'rules_joint_pruned.jsonl.gz',out/'joint_pruned_verification.json')
    if not pv['baseline']['exact_on_audited_domain']:raise AssertionError('joint subset verification FAILED')
    report={'source_model':m['source_model'],'benchmark':m.get('benchmark'),
            'reference_manifest':m,'input_rules_sha256':sha(rules_path),
            'full_rules':len(rules),'active_rules':len(active),'inactive_removed':len(rules)-len(active),
            'joint_pruning':pruning,'active_verification':av['baseline'],
            'joint_pruned_verification':pv['baseline'],
            'cardinality_bounds_on_this_graph':{'lower':pruning['original_loro_essential'],
                                               'upper':pruning['retained_rules']},
            'elapsed_seconds':time.monotonic()-t0,
            'warning':'Fixed-graph oracle one-step compression, not a universal program simplification. No recursive guarantee. Minimum not proved.',
            'code_sha256':sha(__file__)}
    write_json(out/'compression_summary.json',report)
    print('COMPLETE',json.dumps({k:v for k,v in report.items() if k not in ('reference_manifest','joint_pruning')},indent=2),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--rules',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();run(a.bundle,a.rules,a.out)
