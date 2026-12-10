import numpy as np, pandas as pd, os
from sklearn.datasets import load_digits, load_breast_cancer, load_wine
D='data/'
def _fin(X,y,name,maxn=900,seed=0):
    X=np.asarray(X,dtype=np.float32); y=pd.factorize(np.asarray(y))[0].astype(np.int64)
    rng=np.random.RandomState(seed)
    keep=np.isfinite(X).all(1); X,y=X[keep],y[keep]
    if len(y)>maxn:
        idx=rng.permutation(len(y))[:maxn]; X,y=X[idx],y[idx]
    # drop constant columns
    X=X[:,X.std(0)>0]
    return X,y
def load_all():
    T={}
    def csv(n,target=-1,header=None,cat=None):
        df=pd.read_csv(D+n,header=header)
        y=df.iloc[:,target]; X=df.drop(df.columns[target],axis=1)
        X=pd.get_dummies(X).astype(float) if X.select_dtypes(exclude=[np.number]).shape[1] else X
        return X.values,y.values
    T['ionosphere']=_fin(*csv('jb_ionosphere.csv'),'ionosphere')
    T['sonar']=_fin(*csv('jb_sonar.csv'),'sonar')
    T['glass']=_fin(*csv('jb_glass.csv'),'glass')
    T['haberman']=_fin(*csv('jb_haberman.csv'),'haberman')
    T['pima']=_fin(*csv('jb_pima-indians-diabetes.csv'),'pima')
    T['banknote']=_fin(*csv('jb_banknote_authentication.csv'),'banknote')
    T['seeds']=_fin(*csv('jb_wheat-seeds.csv'),'seeds')
    X,y=csv('jb_ecoli.csv'); T['ecoli']=_fin(X,y,'ecoli')
    X,y=csv('jb_abalone.csv'); y=np.digitize(y,[9,11]) ; T['abalone']=_fin(X,y,'abalone')
    T['wine']=_fin(*csv('jb_wine.csv',target=-1),'wine')
    T['oilspill']=_fin(*csv('jb_oil-spill.csv'),'oilspill')
    T['phoneme']=_fin(*csv('jb_phoneme.csv'),'phoneme')
    X,y=csv('jb_german.csv'); T['german']=_fin(X,y,'german')
    d=load_digits(); T['digits']=_fin(d.data,d.target,'digits')
    d=load_breast_cancer(); T['bcancer']=_fin(d.data,d.target,'bcancer')
    p=pd.read_csv(D+'penguins.csv').dropna(); y=p['species']; X=pd.get_dummies(p.drop(columns=['species'])).astype(float); T['penguins']=_fin(X.values,y.values,'penguins')
    t=pd.read_csv(D+'titanic.csv').dropna(subset=['age']); y=t['survived']; X=pd.get_dummies(t.drop(columns=['survived','alive','who','adult_male','deck','embark_town','alone'])).astype(float); T['titanic']=_fin(X.values,y.values,'titanic')
    return T
