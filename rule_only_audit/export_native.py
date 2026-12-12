"""Helpers to run INSIDE your RNNLogic inference environment.
You supply score_all_heads() using the real trained predictor (linear or MLP).
This module does not implement or replace that predictor.
"""
import json, hashlib
from pathlib import Path
import numpy as np
from audit import open_text, write_json

def export_reference(plan_dir, output_jsonl, metadata_path, score_all_heads,
                     decision_rule, checkpoint_sha256, source_model='RNNLogic w/o embeddings'):
    """score_all_heads(relation_name,tail_name,entity_names) -> native scores.
    Must score every head in exactly entity_names order on the frozen context graph.
    If native normalization/softmax uses a candidate set, preserve its true denominator;
    do not renormalize over a top-N list. beta must be fixed using validation ONLY.
    Native score tensor -> detach().cpu().numpy() in your callback if needed.
    """
    plan_dir=Path(plan_dir)
    ee=json.loads((plan_dir/'entities.json').read_text())
    qq=json.loads((plan_dir/'queries.json').read_text())
    plan=json.loads((plan_dir/'plan.json').read_text())
    beta=float(decision_rule['beta']); op=decision_rule['comparison']
    if op not in ('>','>='): raise ValueError('Supported decision comparisons: >, >=')
    with open_text(output_jsonl,'wt') as f:
        for r,t in qq:
            s=np.asarray(score_all_heads(r,t,ee),dtype=float)
            if s.shape!=(len(ee),) or not np.isfinite(s).all(): raise ValueError('bad native score vector')
            accept=s>beta if op=='>' else s>=beta
            f.write(json.dumps({'relation':r,'tail':t,'model_heads':[e for e,b in zip(ee,accept) if b]})+'\n')
    digest=hashlib.sha256(json.dumps({'entities':ee,'queries':qq,'benchmark_sha256':plan['benchmark_sha256']},sort_keys=True).encode()).hexdigest()
    write_json(metadata_path,{'source_model':source_model,'decision_rule':decision_rule,
                             'checkpoint_sha256':checkpoint_sha256,'complete_candidate_scoring':True,
                             'query_plan_sha256':digest})
