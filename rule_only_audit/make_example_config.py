import json
from pathlib import Path
ex=[]
for v in range(1,5):
    common={'benchmark':f'/content/drive/MyDrive/Shared_Benchmarks/fb237_v{v}',
            'mode':'all','split':'test','greedy':False,'fixpoint':True,
            'fixpoint_limits':{'max_iter':10,'max_facts':2_000_000,'max_seconds':1800}}
    ex.append(dict(common,name=f'max_v{v}',source='max',
                   model_ab=f'/content/drive/MyDrive/MaxNeuralLP_repro/rules/fb237_v{v}_max_classification/model_AB.json',
                   threshold=f'/content/drive/MyDrive/MaxNeuralLP_repro/results/fb15k237_v{v}/threshold.json'))
    ex.append(dict(common,name=f'rnnlogic_v{v}',source='rnnlogic',
                   rules=f'/content/drive/MyDrive/RNNLogic_repro/v{v}/rules.jsonl.gz',
                   native_predictions=f'/content/drive/MyDrive/RNNLogic_repro/v{v}/native_test.jsonl.gz',
                   source_metadata=f'/content/drive/MyDrive/RNNLogic_repro/v{v}/native_metadata.json'))
Path('experiments.example.json').write_text(json.dumps({'output_root':'/content/drive/MyDrive/RuleOnly_Audit_v9','experiments':ex},indent=2))
