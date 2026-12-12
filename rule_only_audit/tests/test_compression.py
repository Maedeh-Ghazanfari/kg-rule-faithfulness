import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from audit import *
from prepare import freeze
from compress_full_graph import active_rules, export_rules, verify_export, run, matrices_for_rules

class CompressionTest(unittest.TestCase):
    def test_independent_composer_matches_trie(self):
        ee=['a','b','c','d'];g=Graph([('a','r','b'),('b','s','c'),('a','r','d'),('d','s','c')],ee)
        rs=[Rule('0','h',[],1),Rule('1','h',[('s','in'),('r','in')],.5),
            Rule('2','h',[('r','out')],.8),Rule('3','h',[('absent','in')],.1)]
        for r,mat in zip(rs,matrices_for_rules(g,rs)):
            for j in range(g.n):
                self.assertTrue(np.array_equal(mat.getcol(j).toarray().ravel(),union_vector(g,trie([r]),j)))
    def test_active_and_joint_exports_exhaustive(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);ee=['a','b','c','d'];facts=[('a','r','b'),('b','s','c'),('a','u','c')]
            g=Graph(facts,ee)
            # Rules 0 &1 cover same fact but have different bodies; cannot delete both.
            rs=[Rule('0','h',[('s','in'),('r','in')],.9),Rule('1','h',[('u','in')],.2),
                Rule('2','h',[('absent','in')],.7),Rule('3','h',[],.8)]
            queries=[('h',e) for e in ee]
            freeze(p/'reference',facts,ee,queries,lambda r,t,e:union_vector(g,trie(rs),g.ent[t]),
                   {'source_model':'toy_native_reference','benchmark':'toy','coverage':'all','full_domain':True})
            export_rules(p/'rules.jsonl.gz',rs)
            d=run(p/'reference',p/'rules.jsonl.gz',p/'out')
            self.assertEqual(d['active_rules'],3)
            self.assertEqual(d['joint_pruning']['retained_rules'],2)
            self.assertTrue(d['joint_pruned_verification']['exact_on_audited_domain'])
            # Checkpointed repeat yields the same rule IDs.
            d2=run(p/'reference',p/'rules.jsonl.gz',p/'out')
            self.assertEqual(d2['joint_pruning']['retained_rules'],2)

if __name__=='__main__':unittest.main()
