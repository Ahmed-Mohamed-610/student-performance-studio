import unittest
import numpy as np
import pandas as pd
from pathlib import Path
from tempfile import TemporaryDirectory
from model import DATA
from model import train_models, load_dataset, scenario, FEATURES, SCENARIO_RANGES

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.summary=load_dataset()
        cls.bundle=train_models()
    def test_dataset_quality(self):
        self.assertEqual(self.summary["source_rows"],640)
        self.assertEqual(self.summary["invalid_target_rows"],0)
        self.assertEqual(self.summary["rows"], self.summary["source_rows"]-self.summary["invalid_target_rows"]-self.summary["duplicate_rows"])
        self.assertTrue(self.data.Exam_Score.between(0,100).all())
    def test_split(self):
        b=self.bundle
        self.assertFalse(set(b.training_indices)&set(b.testing_indices))
        self.assertEqual(len(b.training_indices)+len(b.testing_indices), len(self.data))
        groups = pd.util.hash_pandas_object(self.data[FEATURES], index=False)
        self.assertFalse(set(groups.iloc[list(b.training_indices)]) & set(groups.iloc[list(b.testing_indices)]))
        self.assertEqual(b.summary["test_rows"], len(b.test_actual))
    def test_leakage_and_metrics(self):
        b=self.bundle
        self.assertEqual(list(self.data.columns),FEATURES+["Exam_Score"])
        for feature in ("Gender","Learning_Disabilities","Family_Income","Pass_Fail","Exam_Score"):
            self.assertNotIn(feature,FEATURES)
        scaler=b.regression.named_steps["prep"].named_transformers_["numeric"].named_steps["scale"]
        self.assertEqual(int(scaler.n_samples_seen_),b.summary["train_rows"])
        self.assertEqual(b.matrix.sum(),b.summary["test_rows"])
        self.assertTrue(np.isfinite(b.summary["mae"]))
        self.assertTrue(0<=b.summary["balanced_accuracy"]<=1)
    def test_scenarios(self):
        low={k:v[0] for k,v in SCENARIO_RANGES.items()}
        low["Extracurricular_Activities"]="No"
        high={k:v[1] for k,v in SCENARIO_RANGES.items()}
        high["Extracurricular_Activities"]="Yes"
        for x in [low,high]:
            s=scenario(self.bundle,x)
            self.assertTrue(np.isfinite(s["estimated_score"]))
            self.assertTrue(0<=s["neighbor_share"]<=1)
        low["Hours_Studied"]=50
        with self.assertRaises(ValueError): scenario(self.bundle,low)
    def test_nonfinite_feature_is_imputed(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/"fixture.csv"
            raw=pd.read_csv(DATA).astype({"Hours_Studied":float, "Sleep_Hours":float})
            raw.loc[0,"Hours_Studied"]=np.inf
            raw.loc[1,"Sleep_Hours"]=-np.inf
            raw.to_csv(path,index=False)
            data,_=load_dataset(path)
            self.assertTrue(data.Hours_Studied.isna().any())
            self.assertTrue(data.Sleep_Hours.isna().any())
            b=train_models(path)
            self.assertTrue(np.isfinite(b.summary["mae"]))
    def test_determinism(self):
        b2=train_models()
        self.assertEqual(b2.training_indices,self.bundle.training_indices)
        self.assertEqual(b2.testing_indices,self.bundle.testing_indices)
        np.testing.assert_allclose(b2.test_pred,self.bundle.test_pred)

if __name__=="__main__": unittest.main()
