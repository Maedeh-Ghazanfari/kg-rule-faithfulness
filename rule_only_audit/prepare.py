"""Model-dependent preparation. Output is a hashed bundle for model-free audits.
Max adapter uses the v8 NumPy reference scorer and fixed-threshold extraction.
RNNLogic adapter accepts decoded chain rules and native model prediction exports;
no guessed equation, operator-ID mapping, or silently substituted OR predictor.
"""
import argparse, csv, json, shutil, sys, time
from pathlib import Path
import numpy as np
from scipy import sparse
from audit import *

HERE=Path(__file__).resolve().parent

def domain(bench,split,mode='all',sample=100,seed=7):
    bench=Path(bench)
    graphfile={'train':'T_I.txt','valid':'T.txt','test':'S_I.txt'}[split]
    targetfile={'train':'T_M.txt','valid':'V.txt','test':'S_M.txt'}[split]
    facts=triples(bench/graphfile); target=triples(bench/targetfile)
    ents=sorted({x for h,r,t in facts+target for x in (h,t)})
    rels=sorted({r for fn in ('T.txt','V.txt','S_I.txt','S_M.txt') for _,r,_ in triples(bench/fn)})
    ex=examples(bench/(split+'_cls.tsv'))
    if mode=='examples': qs=sorted({(r,t) for h,r,t,y in ex})
    elif mode in ('all','sample'):
        rng=np.random.default_rng(seed); qs=[]
        for r in rels:
            tails=ents if mode=='all' else sorted(rng.choice(ents,min(sample,len(ents)),replace=False).tolist())
            qs.extend((r,t) for t in tails)
    else: raise ValueError('mode must be all, sample or examples')
    meta={'benchmark':bench.name,'split':split,'coverage':mode,'sample_per_relation':sample if mode=='sample' else None,
          'query_plan_seed':seed,'possible_relation_tail_queries':len(ents)*len(rels),
          'audited_queries':len(qs),'candidate_heads_per_query':len(ents),
          'full_domain':len(qs)==len(ents)*len(rels),
          'benchmark_sha256':{fn:sha(bench/fn) for fn in (graphfile,targetfile,split+'_cls.tsv','manifest.json')},
          'context_file':graphfile,'constant_universe':'context + positive target endpoints; target edges are NOT inserted',
          'query_convention':'relation(head,tail); one row predicts all heads for a fixed relation,tail'}
    return facts,ents,qs,meta

def freeze(out,facts,entities,queries,predict,metadata):
    """predict(relation,tail,entities) returns 1-D Boolean native decisions for ALL entities.
    It MUST compute the native source model, not OR over the extracted rules.
    """
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    write_json(out/'entities.json',entities);write_json(out/'queries.json',queries)
    with open(out/'context.tsv','w') as f:
        for h,r,t in sorted(set(facts)): f.write(f'{h}\t{r}\t{t}\n')
    indptr=[0]; indices=[]
    for j,(r,t) in enumerate(queries):
        v=np.asarray(predict(r,t,entities))
        if v.shape!=(len(entities),) or v.dtype!=np.bool_:
            raise ValueError('predict must return Boolean vector in exact entities order')
        indices.extend(np.flatnonzero(v).tolist()); indptr.append(len(indices))
        if (j+1)%1000==0: print('frozen queries',j+1,'/',len(queries),flush=True)
    mat=sparse.csr_matrix((np.ones(len(indices),dtype=bool),np.asarray(indices,dtype=np.int64),np.asarray(indptr,dtype=np.int64)),shape=(len(queries),len(entities)))
    sparse.save_npz(out/'model_predictions.npz',mat,compressed=True)
    names=['context.tsv','entities.json','queries.json','model_predictions.npz']
    write_json(out/'manifest.json',dict(metadata,schema=SCHEMA,sha256={n:sha(out/n) for n in names}))
    return out

def prepare_max(bench,model_path,threshold_path,out,split='test',mode='all',sample=100,seed=7):
    sys.path.insert(0,str(HERE/'vendor'))
    import max_cls as C, max_rules as M
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    model=C.load_model(str(model_path)); raw=model['raw']; beta=float(read_json(threshold_path)['beta'])
    if raw.get('aggregation') not in ('max','max-product','max_product'): # actual saved metadata checked below
        raise ValueError('Expected max aggregation; got '+str(raw.get('aggregation')))
    if not raw.get('no_norm'): raise ValueError('no_norm required for this reference adapter')
    facts,ents,qs,meta=domain(bench,split,mode,sample,seed)
    if set(r for r,t in qs)-set(model['relation_index']): raise ValueError('query relation absent from model')
    g=C.Graph(facts,model['relation_index'],extra_entities=ents); scorer=C.MaxScorer(model)
    ent_reorder=np.asarray([g.ent[e] for e in ents])
    def predict(r,t,entities):
        v=scorer.vector(g,model['relation_index'][r],g.ent[t])[ent_reorder]>beta
        scorer._cache.clear();return v
    # Saved native scores are a stronger check than agreement with extracted rules.
    checks=[]
    for name in ('valid_examples_scores.tsv','test_examples_scores.tsv'):
        p=Path(model_path).parent/name
        if not p.exists(): p=Path(threshold_path).parent/name
        if not p.exists(): continue
        sp='valid' if name.startswith('valid') else 'test'
        ff,ee,_,_=domain(bench,sp,'examples'); gg=C.Graph(ff,model['relation_index'],extra_entities=ee)
        with open(p) as f: rows=list(csv.DictReader(f,delimiter='\t'))
        ts=[(r['head'],r['relation'],r['tail']) for r in rows]
        ref=np.asarray([float(r['score']) for r in rows]); got=scorer.score(gg,model['relation_index'],ts);scorer._cache.clear()
        err=float(np.max(abs(ref-got))) if len(ref) else 0.
        if not np.allclose(ref,got,atol=1e-12,rtol=1e-10): raise ValueError('native saved-score mismatch '+name)
        checks.append({'file':name,'sha256':sha(p),'n_examples':len(ref),'max_abs_score_error':err})
    meta.update({'source_model':'max-Neural-LP','decision_rule':{'comparison':'>','beta':beta,'gamma':beta},
                 'model_sha256':sha(model_path),'threshold_sha256':sha(threshold_path),
                 'adapter_code_sha256':{'max_cls':sha(HERE/'vendor/max_cls.py'),'max_rules':sha(HERE/'vendor/max_rules.py')},
                 'adapter':'v8 NumPy max-product scorer, saved-score checked when TSVs supplied',
                 'saved_score_checks':checks})
    freeze(out/'reference',facts,ents,qs,predict,meta)
    pool=out/'rules.jsonl.gz'; rule_id=0; raw_count=0; lengths=collections.Counter()
    opname=raw['operator_names']; shared=raw['operator_names_same_for_all_queries']
    # Explicit per-query export: cap failure raises. Never raise gamma to fit memory.
    with open_text(pool,'wt') as f:
        for q in sorted(model['q']):
            if q>=model['R']:continue
            ops,mems=model['q'][q]
            rawrules=M.enumerate_raw_rules([list(x) for x in ops]+[[0.]*model['num_operator']],
                                           [list(x) for x in mems],beta,max_entries=2_000_000)
            raw_count+=len(rawrules); cons=M.consolidate_max(rawrules)
            names=opname if shared else opname[str(q)]
            for body,w in cons:
                bb=[]
                for k in body:
                    base=k%model['R']; expected=model['query_names'][base]
                    expected_name=expected if k<model['R'] else 'inv_'+expected
                    if names[str(k)]!=expected_name: raise ValueError('operator mapping not supported; decode explicitly')
                    bb.append({'rel':expected,'direction':'in' if k<model['R'] else 'out'})
                rec={'rule_id':str(rule_id),'head_rel':model['query_names'][q],'body':bb,'weight':w}
                f.write(json.dumps(rec,separators=(',',':'))+'\n');rule_id+=1;lengths[len(bb)]+=1
    write_json(out/'extraction.json',{'source':'max-Neural-LP','gamma':beta,'beta':beta,
               'truncated':False,'raw_unfoldings':raw_count,'unique_forward_rules':rule_id,
               'length_histogram':dict(lengths),'rules_sha256':sha(pool),
               'note':'forward-headed rules may use BOTH forward and inverse body operators'})
    return out

def query_plan(bench,out,split='test',mode='all',sample=100,seed=7):
    facts,ents,qs,meta=domain(bench,split,mode,sample,seed)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    write_json(out/'entities.json',ents);write_json(out/'queries.json',qs)
    write_json(out/'plan.json',meta)
    return out

def prepare_native(bench,normalized_rules,native_predictions,source_metadata,out,split='test',mode='all',sample=100,seed=7):
    """RNNLogic interchange. Each JSONL line: relation, tail, model_heads (entity names).
    Export ALL planned queries including those with zero accepted heads. No top-N truncation.
    Native metadata must attest decision protocol and complete candidate scoring.
    """
    facts,ents,qs,meta=domain(bench,split,mode,sample,seed)
    source=read_json(source_metadata)
    for k in ('source_model','decision_rule','checkpoint_sha256','complete_candidate_scoring','query_plan_sha256'):
        if k not in source: raise ValueError('missing source metadata: '+k)
    if source['complete_candidate_scoring'] is not True:raise ValueError('Top-N candidate exports are not full binary predictions')
    expected=hashlib.sha256(json.dumps({'entities':ents,'queries':qs,'benchmark_sha256':meta['benchmark_sha256']},sort_keys=True).encode()).hexdigest()
    if source['query_plan_sha256']!=expected: raise ValueError('Native reference produced for a different query/universe plan')
    pred={}; universe=set(ents)
    with open_text(native_predictions) as f:
        for line in f:
            d=json.loads(line);key=(d['relation'],d['tail']); heads=d['model_heads']
            if key in pred:raise ValueError('duplicate native query')
            if not set(heads)<=universe:raise ValueError('native head outside entity universe')
            pred[key]=set(heads)
    if set(pred)!=set(map(tuple,qs)):raise ValueError('Native queries must match plan exactly (including empty outputs)')
    rr=load_rules(normalized_rules)
    if any(r.head not in {r for r,t in qs} for r in rr) and mode=='all': raise ValueError('rule head outside plan')
    meta.update({k:source[k] for k in ('source_model','decision_rule','checkpoint_sha256','complete_candidate_scoring','query_plan_sha256')});meta['native_export_metadata']=source;meta.update({'rules_sha256':sha(normalized_rules),'native_predictions_sha256':sha(native_predictions)})
    freeze(Path(out)/'reference',facts,ents,qs,lambda r,t,ee:np.asarray([e in pred[(r,t)] for e in ee],dtype=bool),meta)
    Path(out).mkdir(parents=True,exist_ok=True)
    # Normalize compression independent of input suffix.
    with open_text(normalized_rules) as src,open_text(Path(out)/'rules.jsonl.gz','wt') as dst:
        shutil.copyfileobj(src,dst)
    return Path(out)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=['max','rnnlogic','plan'],required=True)
    ap.add_argument('--bench',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--split',choices=['train','valid','test'],default='test');ap.add_argument('--mode',choices=['all','examples','sample'],default='all')
    ap.add_argument('--sample',type=int,default=100);ap.add_argument('--seed',type=int,default=7)
    ap.add_argument('--model-ab');ap.add_argument('--threshold');ap.add_argument('--rules');ap.add_argument('--native-predictions');ap.add_argument('--source-metadata')
    a=ap.parse_args(); common=dict(split=a.split,mode=a.mode,sample=a.sample,seed=a.seed)
    if a.model=='max': prepare_max(a.bench,a.model_ab,a.threshold,a.out,**common)
    elif a.model=='plan': query_plan(a.bench,a.out,**common)
    else:prepare_native(a.bench,a.rules,a.native_predictions,a.source_metadata,a.out,**common)
