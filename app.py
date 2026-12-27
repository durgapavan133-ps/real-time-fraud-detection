"""Educational online fraud scoring, using an explicitly synthetic chronological dataset."""
from functools import lru_cache
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score

FEATURES=['log_amount','velocity_1h','distance_km','new_device','hour_sin','hour_cos']

def data(n=12000,seed=42):
    rng=np.random.default_rng(seed)
    amounts=rng.lognormal(3.5,1.15,n)
    velocity=rng.poisson(2,n)
    distance=rng.exponential(35,n)
    device=rng.binomial(1,.12,n)
    hour=rng.integers(0,24,n)
    x=np.c_[np.log1p(amounts),velocity,distance,device,np.sin(hour*np.pi/12),np.cos(hour*np.pi/12)]
    risk=-7.3+.44*x[:,0]+.48*velocity+.008*distance+1.4*device
    prob=1/(1+np.exp(-risk))
    y=rng.binomial(1,prob)
    return x,y

def features(body):
    return np.array([[np.log1p(body.amount),body.velocity_1h,body.distance_km,int(body.new_device),np.sin(body.hour*np.pi/12),np.cos(body.hour*np.pi/12)]])

@lru_cache
def train():
    x,y=data()
    a,b=int(len(x)*.6),int(len(x)*.8)
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,random_state=42))
    model.fit(x[:a],y[:a])
    p=model.predict_proba(x[a:b])[:,1]
    candidates=np.linspace(.02,.8,100)
    threshold=float(max(candidates,key=lambda t:f1_score(y[a:b],p>=t,zero_division=0)))
    test=model.predict_proba(x[b:])[:,1]
    labels=test>=threshold
    return model,threshold,{'test_pr_auc':float(average_precision_score(y[b:],test)),'test_roc_auc':float(roc_auc_score(y[b:],test)),'precision':float(precision_score(y[b:],labels,zero_division=0)),'recall':float(recall_score(y[b:],labels,zero_division=0)),'f1':float(f1_score(y[b:],labels,zero_division=0)),'test_fraud_rate':float(y[b:].mean()),'threshold':threshold}

class Transaction(BaseModel):
    amount:float=Field(ge=0,le=1e7)
    velocity_1h:int=Field(ge=0,le=500)
    distance_km:float=Field(ge=0,le=20000)
    new_device:bool
    hour:int=Field(ge=0,le=23)

app=FastAPI(title='Fraud Risk Scoring',description='Simulation on synthetic data only; no real transaction decisions.')
@app.get('/health')
def health(): return {'status':'ok'}
@app.get('/metrics')
def metrics(): return {'dataset':'synthetic chronological 60/20/20 split',**train()[2]}
@app.post('/score')
def score(body:Transaction):
    model,t,_=train()
    x=features(body)
    p=float(model.predict_proba(x)[0,1])
    z=model[0].transform(x)[0]*model[1].coef_[0]
    explanations=sorted(zip(FEATURES,map(float,z)),key=lambda pair:abs(pair[1]),reverse=True)
    return {'risk_score':p,'flag_for_review':p>=t,'threshold':t,'log_odds_contributions':dict(explanations)}

if __name__=='__main__':
    import json
    print(json.dumps(metrics(),indent=2))
