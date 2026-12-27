import unittest
from fastapi.testclient import TestClient
from app import app,train

class Tests(unittest.TestCase):
    def test_metrics(self):
        _,t,m=train()
        self.assertTrue(0<t<1)
        self.assertTrue(0<=m['test_pr_auc']<=1)
    def test_scores(self):
        c=TestClient(app)
        base={'amount':500,'velocity_1h':12,'distance_km':100,'new_device':True,'hour':12}
        r=c.post('/score',json=base)
        self.assertEqual(r.status_code,200)
        self.assertTrue(0<=r.json()['risk_score']<=1)
        self.assertEqual(len(r.json()['log_odds_contributions']),6)
        self.assertEqual(c.post('/score',json={**base,'amount':-2}).status_code,422)
