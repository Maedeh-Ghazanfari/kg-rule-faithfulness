"""Run configured model/version pairs. Missing inputs are recorded, never fabricated.
python run_sweep.py experiments.json
"""
import sys, traceback
from pathlib import Path
from audit import *
from prepare import prepare_max, prepare_native

def run(config):
    cfg=read_json(config);summary=[]
    for exp in cfg['experiments']:
        name=exp['name'];out=Path(cfg['output_root'])/name
        print('\nEXPERIMENT',name,flush=True)
        try:
            common={'split':exp.get('split','test'),'mode':exp.get('mode','all'),
                    'sample':exp.get('sample',100),'seed':exp.get('seed',7)}
            if exp['source']=='max':
                prepare_max(exp['benchmark'],exp['model_ab'],exp['threshold'],out,**common)
            elif exp['source']=='rnnlogic':
                prepare_native(exp['benchmark'],exp['rules'],exp['native_predictions'],exp['source_metadata'],out,**common)
            else:raise ValueError('unknown source')
            rr=load_rules(out/'rules.jsonl.gz')
            r=evaluate(out/'reference',rr,out/'results',greedy=exp.get('greedy',False),
                       examples_path=Path(exp['benchmark'])/(common['split']+'_cls.tsv'))
            fp=None
            if exp.get('fixpoint',False):
                fp=fixpoint(out/'reference',rr,out/'results/fixpoint.json',**exp.get('fixpoint_limits',{}))
            row={'name':name,'status':'complete','scope':r['reference_manifest']['coverage'],
                 'full_domain':r['reference_manifest']['full_domain'],
                 'rules':len(rr),'baseline':r['baseline'],'loro':r['loro'],
                 'fixpoint_status':fp['status'] if fp else 'not_run'}
        except Exception as e:
            traceback.print_exc();row={'name':name,'status':'failed','error':str(e)}
        summary.append(row);write_json(Path(cfg['output_root'])/'sweep_summary.json',summary)
    return summary
if __name__=='__main__':run(sys.argv[1])
