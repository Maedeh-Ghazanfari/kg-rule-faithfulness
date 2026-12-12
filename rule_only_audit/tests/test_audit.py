import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from audit import *
from prepare import freeze

class TestAudit(unittest.TestCase):
    def setUp(self):
        self.ee=['a','b','c']; self.g=Graph([('a','r','b'),('b','s','c')],self.ee)
    def test_orientation_and_inverse(self):
        rr=[Rule('0','h',[('s','in'),('r','in')],1)]
        self.assertEqual(np.flatnonzero(union_vector(self.g,trie(rr),2)).tolist(),[0])
        self.assertEqual(np.flatnonzero(union_vector(self.g,trie([Rule('1','h',[('r','out')],1)]),0)).tolist(),[1])
    def test_empty_and_prefix(self):
        rs=[Rule('0','h',[],1),Rule('1','h',[('s','in')],1),Rule('2','h',[('s','in'),('r','in')],1)]
        self.assertEqual(np.flatnonzero(union_vector(self.g,trie(rs),2)).tolist(),[0,1,2])
    def test_natural_conversion(self):
        d=natural_chain(0,'h',[('r','out'),('s','out')],.4)
        self.assertEqual(d['body'],[{'rel':'s','direction':'in'},{'rel':'r','direction':'in'}])
    def test_reverse_delete_joint_vs_loro(self):
        support=[{0},{0}]
        keep=reverse_delete(support,[0,1],1)
        self.assertEqual(len(keep),1) # both individually redundant; cannot delete both
    def test_counts_not_path_multiplicity(self):
        gg=Graph([('a','r','b'),('a','r','c'),('b','s','d'),('c','s','d')],['a','b','c','d'])
        rr=[Rule('0','h',[('s','in'),('r','in')],1)]
        f=list(firings(gg,trie(rr),3)); self.assertEqual(int(f[0][1].sum()),1)
    def test_full_audit_and_greedy(self):
        with tempfile.TemporaryDirectory() as td:
            qs=[('h','c')]; vv=np.asarray([True,False,False])
            freeze(Path(td)/'b',[('a','r','b'),('b','s','c')],self.ee,qs,lambda *a:vv,
                   {'schema':SCHEMA,'source_model':'toy native','coverage':'all_planned'})
            rr=[Rule('0','h',[('s','in'),('r','in')],1),Rule('1','h',[('r','in')],.5)]
            result=evaluate(Path(td)/'b',rr,Path(td)/'o',ks=(1,),greedy=True)
            self.assertTrue(result['baseline']['exact_on_audited_domain'])
            self.assertEqual(result['loro']['essential'],1)
            self.assertEqual(result['loro']['average_supporting_rules_per_derived_fact'],1)
            self.assertEqual(result['joint_pruning']['kept_audited_head_rules'],1)
    def test_fixpoint_and_limits(self):
        with tempfile.TemporaryDirectory() as td:
            facts=[('a','r','b'),('b','r','c')];qs=[('r',e) for e in self.ee]
            g=Graph(facts,self.ee)
            one=[Rule('0','r',[('r','in'),('r','in')],1)]
            # Add length-3 recursive effects on a 4-node graph.
            ee=['a','b','c','d'];facts.append(('c','r','d'));g=Graph(facts,ee);qs=[('r',e) for e in ee]
            freeze(Path(td)/'b',facts,ee,qs,lambda r,t,e:union_vector(g,trie(one),g.ent[t]),{'source_model':'toy'})
            d=fixpoint(Path(td)/'b',one,Path(td)/'fp.json',max_iter=10)
            self.assertEqual(d['status'],'converged')
            self.assertGreater(d['additional_rule_facts_vs_one_step'],0)
            self.assertFalse(d['fixpoint_vs_source_on_reference_domain']['exact_on_audited_domain'])
            capped=fixpoint(Path(td)/'b',one,Path(td)/'cap.json',max_iter=1)
            self.assertFalse(capped['is_fixpoint']);self.assertNotIn('fixpoint_derived_facts',capped)
    def test_hash_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            freeze(td,[],['a'],[('r','a')],lambda *a:np.asarray([False]),{'source_model':'toy'})
            Path(td,'context.tsv').write_text('a\tr\ta\n')
            with self.assertRaises(ValueError):load_bundle(td)
    def test_undefined_and_empty_exact(self):
        d=compare_counts(0,0,0,3,0,1)
        self.assertIsNone(d['soundness']);self.assertTrue(d['exact_on_audited_domain'])

if __name__=='__main__':unittest.main()
