"""Numerical and temporal regression tests for the W1-W3 CLI."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, fbeta_score, matthews_corrcoef

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import v5_modeling as v


class ThresholdTest(unittest.TestCase):
    def test_ties_and_confusion(self):
        y = np.array([0,1,0,1,1,0,0,1])
        for s in (np.ones(len(y)), np.array([1,.8,.8,.8,.5,.5,.3,.3])):
            t = v.scan_thresholds(y,s)
            self.assertEqual(len(t),len(set(s))+1)
            self.assertEqual(t.iloc[0].precision,0)
            for a in t.itertuples():
                pred = s>=a.threshold
                self.assertEqual((a.tn,a.fp,a.fn,a.tp),tuple(confusion_matrix(y,pred).ravel()))
                for beta,metric in ((.5,a.f05),(1,a.f1),(2,a.f2)):
                    self.assertAlmostEqual(metric,fbeta_score(y,pred,beta=beta))
                self.assertAlmostEqual(a.mcc,matthews_corrcoef(y,pred))
                self.assertAlmostEqual(a.false_positive_rate,1-a.specificity)
            self.assertAlmostEqual(t.ap.iloc[0],np.dot(np.diff(t.recall),t.precision.iloc[1:]))

    def test_unreachable_and_frontier(self):
        t = v.scan_thresholds([0,0,1,1,0],[1,.9,.8,.7,.6])
        p = v.operating_points(t)
        self.assertEqual(p["P60"]["status"],"NOT_REACHABLE")
        self.assertEqual(p["R90"]["precision"],.5)
        self.assertEqual(p["balanced"]["tp"],2)
        self.assertEqual(v.pr_frontier(t).inspected.tolist(),[4])
        u = pd.DataFrame(dict(tp=[1,2,2,3,3],inspected=[1,2,2,4,5],precision=[1,1,1,.75,.6]))
        self.assertEqual(set(v.combined_frontier(u).index),{1,2,3})

    def test_exact_budgets(self):
        y = (np.arange(5333)%7==0).astype(int)
        score = np.arange(len(y))%3
        for a in v.threshold_budgets(y,score):
            mask = v.top_mask(score,a["budget_pct"])
            self.assertEqual(mask.sum(),a["inspected"])
            self.assertEqual(y[mask].sum(),a["tp"])
            self.assertTrue(a["split_tie"])

    def test_invalid_inputs(self):
        for y,s in [([1,0],[1,np.inf]),([0,1],[0,np.nan]),([0,0],[1,1]),([0,2],[1,1])]:
            with self.assertRaises(ValueError):
                v.scan_thresholds(y,s)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"scores.parquet"
            ref = pd.DataFrame(dict(Id=[2,1]))
            for ids in ([1,1],[1],[1,3],[1,2]):
                pd.DataFrame(dict(Id=ids,prediction=[.1,.3][:len(ids)])).to_parquet(path)
                if ids==[1,2]:
                    np.testing.assert_equal(v.checked_scores(path,ref),[.3,.1])
                else:
                    with self.assertRaises((ValueError,KeyError)):
                        v.checked_scores(path,ref)

    def test_forward_boundary_and_label_invariance(self):
        h = pd.DataFrame(dict(fold=[1]*5+[2]*4,start=[0]*5+[10]*4,end=[8,9,8,9,10]+[11]*4,
                              outside=[True,True,False,False,False,True,True,False,False],
                              Response=[1,0,1,0,1,1,0,1,0],model=[.8,.3,.4,.2,.1,.7,.6,.5,.1]))
        prior = v.forward_history(h,"model",2)
        self.assertEqual(len(prior),4)
        def apply(frame):
            rows = pd.DataFrame(v.forward_points(prior,frame,"model",dict(fold=2)))
            return rows.query("criterion=='f1'").reset_index(drop=True)
        a = apply(h.iloc[5:])
        b = apply(h.iloc[5:].assign(Response=lambda x:1-x.Response))
        pd.testing.assert_frame_equal(a[["threshold","present_threshold","outside_threshold"]],
                                      b[["threshold","present_threshold","outside_threshold"]])
        self.assertEqual(a.iloc[-1].inspected,1)
        self.assertEqual(a.iloc[-1].tp,1)


class ReferenceTest(unittest.TestCase):
    def test_series_breaks(self):
        import advanced_feature_engineering as af
        ids=np.array([1,2,3,5,6,7,8,9])
        starts=np.array([1,1,2,2,2,np.nan,np.nan,2])
        begin,size,group=af.bosch_series(ids,starts)
        np.testing.assert_array_equal(begin,[0,2,3,5,6,7])
        np.testing.assert_array_equal(size,[2,1,2,1,1,1])
        np.testing.assert_array_equal(group,[0,0,1,2,2,3,4,5])
        with self.assertRaises(Exception):
            af.bosch_series(ids[::-1],starts)

    def test_original_and_sorted_gaps(self):
        import advanced_feature_engineering as af
        vals=np.array([4,9,5,6])
        pos=np.array([0,1,2,3])
        order=np.array([0,2,3,1])
        prev,nxt=af.competition_neighbors(vals,order,pos)
        np.testing.assert_array_equal(prev,[0,3,1,1])
        np.testing.assert_array_equal(nxt,[-1,0,-1,-3])
        prev,nxt=af.competition_neighbors(vals,order,pos,reverse=True,lag=2,boundary=99)
        np.testing.assert_array_equal(prev,[99,-4,99,-2])
        np.testing.assert_array_equal(nxt,[2,99,4,99])

    def test_two_sided_train_levels(self):
        from scipy.stats import fisher_exact
        n,bad=101,11
        size=np.array([1,9,19,35,51,89,98,101])
        hit=np.array([0,4,1,8,3,8,10,11])
        actual=v.fisher_levels(size,hit,n,bad,{})
        expected=[fisher_exact([[h,s-h],[bad-h,n-bad-s+h]]).pvalue for s,h in zip(size,hit)]
        np.testing.assert_allclose(actual,expected,rtol=1e-8,atol=1e-12)

    def test_woe_zero_and_unseen(self):
        import advanced_feature_engineering as af
        w=af.reference_woe(np.array([2,0,8,0]),np.array([0,1,1,0]))
        np.testing.assert_allclose(w[:3],np.log([.8,.1,1.6]))
        self.assertTrue(np.isnan(w[-1]))

    def test_batch_forest_stream(self):
        from sklearn.ensemble import RandomForestClassifier
        data=np.random.RandomState(8).normal(size=(120,7))
        y=np.arange(len(data))%7==0
        whole=RandomForestClassifier(n_estimators=12,random_state=11).fit(data,y)
        state=np.random.RandomState(11)
        batches=[RandomForestClassifier(n_estimators=4,random_state=state).fit(data,y) for _ in range(3)]
        self.assertEqual([tree.random_state for tree in whole.estimators_],
                         [tree.random_state for batch in batches for tree in batch.estimators_])
        np.testing.assert_allclose(whole.predict_proba(data),np.mean([q.predict_proba(data) for q in batches],axis=0))

    def test_duplicate_keys_and_prediction_coverage(self):
        ref=pd.DataFrame({"Id":[1,2,3]})
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"pred.parquet"
            for ids,score in [([3,1,2],[.3,.1,.2]),([1,1,2],[.1,.2,.3]),
                              ([1,2],[.1,.2]),([1,2,3],[.1,np.nan,.2])]:
                pd.DataFrame(dict(Id=ids,prediction=score)).to_parquet(path,index=False)
                if ids==[3,1,2]:
                    np.testing.assert_allclose(v.checked_scores(path,ref),[.1,.2,.3])
                else:
                    with self.assertRaises(Exception):
                        v.checked_scores(path,ref)

    def test_group_and_temporal_isolation(self):
        out=Path(__file__).resolve().parents[1]/"results/modeling/kaggle_reproduction"
        if not (out/"population.parquet").exists():
            self.skipTest("Run the Bosch reference cache first")
        x=pd.read_parquet(out/"population.parquet")
        self.assertEqual((len(x),x.Id.nunique(),x.Response.sum()),(690157,690157,5091))
        design=v.reference_design(x,out,full=(out/"memberships_full.parquet").exists())
        for split,(tr,te) in design.items():
            self.assertFalse(np.intersect1d(tr,te).size)
            if split.startswith("W"):
                self.assertLess(x.end.iloc[tr].max(),x.start.iloc[te].min())
            if split.startswith("D"):
                for key in ("series","start","duplicate","date_duplicate"):
                    self.assertFalse(np.intersect1d(x[key].to_numpy()[tr],x[key].to_numpy()[te]).size)


if __name__=="__main__":
    unittest.main()
