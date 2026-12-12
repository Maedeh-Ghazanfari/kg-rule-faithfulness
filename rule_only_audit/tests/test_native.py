import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit import *
from prepare import query_plan, prepare_native
from export_native import export_reference

class NativeTest(unittest.TestCase):
    def test_native_roundtrip_and_missing_query(self):
        with tempfile.TemporaryDirectory() as td:
            b=Path(td)/'fb237_v1';b.mkdir()
            for f in ('T.txt','V.txt','S_I.txt','S_M.txt','T_I.txt','T_M.txt'):
                (b/f).write_text('a\tr\tb\n')
            (b/'manifest.json').write_text('{}')
            (b/'test_cls.tsv').write_text('head\trelation\ttail\tlabel\na\tr\tb\t1\n')
            plan=Path(td)/'plan';query_plan(b,plan,mode='all')
            native=Path(td)/'n.jsonl.gz';meta=Path(td)/'meta.json'
            export_reference(plan,native,meta,lambda r,t,e:np.asarray([.9 if h=='a' and t=='b' else .1 for h in e]),
                             {'beta':.5,'comparison':'>','score_semantics':'toy'},'toy-checkpoint')
            rules=Path(td)/'rules.jsonl';rules.write_text(json.dumps(natural_chain(0,'r',[('r','out')],1))+'\n')
            out=Path(td)/'bundle';prepare_native(b,rules,native,meta,out,mode='all')
            r=evaluate(out/'reference',load_rules(out/'rules.jsonl.gz'),out/'o',ks=(1,))
            self.assertTrue(r['baseline']['exact_on_audited_domain'])
            # Explicitly reject a top-N rather than full candidate export.
            mm=read_json(meta);mm['complete_candidate_scoring']=False;write_json(meta,mm)
            with self.assertRaises(ValueError):prepare_native(b,rules,native,meta,out,mode='all')

if __name__=='__main__':unittest.main()
