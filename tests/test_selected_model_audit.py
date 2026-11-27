import unittest
import numpy as np
from src.missingness_diagnostics import little_mcar
from src.selected_model_audit import calibration_groups,summarize


class SelectedModelAuditTests(unittest.TestCase):
    def test_little_matches_direct_complete_data_mle_when_no_gaps(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(100,3))
        r=little_mcar(x)
        self.assertEqual(r['df'],0);self.assertIsNone(r['p_value']);self.assertAlmostEqual(r['statistic'],0,places=9)

    def test_little_is_invariant_to_affine_units_and_row_order(self):
        rng=np.random.default_rng(3);x=rng.normal(size=(300,3));x[rng.random(x.shape)<.2]=np.nan
        a=little_mcar(x);b=little_mcar((x*np.array([2,10,.1])+[5,20,8])[::-1])
        self.assertTrue(a['converged']);self.assertGreater(a['df'],0)
        self.assertAlmostEqual(a['statistic'],b['statistic'],places=7)
        with self.assertRaises(ValueError):little_mcar(np.ones((10,3)))
        with self.assertRaises(ValueError):little_mcar(x,max_iter=1)

    def test_little_matches_closed_form_monotone_normal_mle(self):
        rng=np.random.default_rng(11);x=rng.normal(size=(200,2));x[:,1]=.6*x[:,0]+x[:,1]
        x[:70,1]=np.nan
        observed=x[70:];design=np.column_stack([np.ones(len(observed)),observed[:,0]])
        intercept,beta=np.linalg.lstsq(design,observed[:,1],rcond=None)[0]
        mu1=x[:,0].mean();v1=x[:,0].var();res=observed[:,1]-design@np.array([intercept,beta])
        mu=np.array([mu1,intercept+beta*mu1]);cov=np.array([[v1,beta*v1],[beta*v1,beta*beta*v1+np.mean(res**2)]])
        delta1=x[:70,0].mean()-mu1;delta2=observed.mean(axis=0)-mu
        expected=70*delta1**2/v1+130*delta2@np.linalg.solve(cov,delta2)
        self.assertAlmostEqual(little_mcar(x)['statistic'],expected*199/200,places=5)

    def test_calibration_does_not_split_tied_scores(self):
        y=np.tile([0,1],50);p=np.full(100,.15);g=np.repeat(np.arange(10),10)
        rows=calibration_groups(y,p,g,reps=0)
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['n'],100)
        self.assertAlmostEqual(rows[0]['observed_rate'],.5)

    def test_subgroup_summary_preserves_global_allocation(self):
        r=summarize([1,0,1],[.3,.2,.1],[True,False,False],[1,2,3],reps=0)
        self.assertEqual(r['selected_n'],1);self.assertEqual(r['fn'],1)
        self.assertEqual(r['fp'],0);self.assertTrue(r['sparse_group'])
        self.assertTrue(np.isnan(r['recall_at_capacity_ci_low']))
