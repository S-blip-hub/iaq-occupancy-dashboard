import json,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from occupancy_ml import *
i,o,e,q=load()
d=i.join(o,how='left').join(e,how='left')
print('lightfan hist',np.histogram(e.lightfan.dropna(),bins=[0,.001,.01,.02,.03,.05,.07,.09,.12])[0], 'ac',np.histogram(e.ac.dropna(),bins=[0,.001,.05,.2,.5,1.1])[0])
d['use']=np.where(d.lightfan.isna()&d.ac.isna(),np.nan,((d.lightfan>0.02)|(d.ac>0.05)).astype(float))
def feats(d):
    F=pd.DataFrame(index=d.index); c=d.in_co2.interpolate(limit=2)
    F['co2']=c; F['co2_gap']=c-d.out_co2
    for k in (1,2,4,8): F[f'dco2_{k}']=c-c.shift(k)
    F['co2_roll2h']=c.rolling(8).mean(); F['co2_vs_day_min']=c-c.rolling(96,min_periods=48).min()
    F['temp']=d.in_temp; F['dtemp_4']=d.in_temp-d.in_temp.shift(4); F['temp_gap']=d.in_temp-d.out_temp
    F['rh']=d.in_rh; F['ah']=d.in_ah; F['drh_4']=d.in_rh-d.in_rh.shift(4)
    h=d.index.hour+d.index.minute/60; F['hs'],F['hc']=np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24); F['wknd']=(d.index.dayofweek>=5).astype(int)
    return F
F=feats(d); ok=d.use.notna()&F.co2.notna()&F.temp.notna(); X,y=F[ok],d.use[ok].astype(int)
cut=X.index[int(.7*len(X))].normalize(); tr,te=X.index<cut,X.index>=cut
print('rows',len(X),'base rate',y.mean().round(3),'cut',cut,'train',tr.sum(),'test',te.sum(),'test rate',y[te].mean().round(3))
Xi=X.fillna(X[tr].median())
M={'rule_co2_gap60':None,'logistic':make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight='balanced')),
 'random_forest':RandomForestClassifier(400,min_samples_leaf=20,class_weight='balanced_subsample',n_jobs=2,random_state=0),
 'gradient_boosting':HistGradientBoostingClassifier(max_iter=200,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=5,class_weight='balanced',random_state=0)}
cv=TimeSeriesSplit(5); R={}
for n,m in M.items():
    if m is None: p=((X.co2_gap>60)|(X.dco2_4>40)).astype(int)[te]; s=X.co2_gap.fillna(0)[te]; c=None; th=None
    else:
        c=cross_val_score(m,Xi[tr],y[tr],cv=cv,scoring='average_precision').mean()
        # threshold picked on last 20% of the training period only
        k=int(.8*tr.sum()); a,b=Xi[tr].iloc[:k],Xi[tr].iloc[k:]; m.fit(a,y[tr].iloc[:k]); pv=m.predict_proba(b)[:,1]
        ths=np.linspace(.1,.95,86); th=ths[np.argmax([f1_score(y[tr].iloc[k:],pv>t) for t in ths])]
        m.fit(Xi[tr],y[tr]); s=m.predict_proba(Xi[te])[:,1]; p=(s>th).astype(int)
    R[n]=dict(cv_ap=c,th=th,auc=roc_auc_score(y[te],s),ap=average_precision_score(y[te],s),f1=f1_score(y[te],p),prec=precision_score(y[te],p),rec=recall_score(y[te],p),acc=accuracy_score(y[te],p),bal=balanced_accuracy_score(y[te],p))
print(pd.DataFrame(R).T.astype(float).round(3).to_string())
# ---- CO2 forecast, 1 h and 2h ahead
for H in (4,8):
    c=d.in_co2.interpolate(limit=2); T=c.shift(-H); G=F.copy(); 
    for k in (92,96,672): G[f'lag{k}']=c.shift(k-H if k!=92 else 92)
    G['sameTimeYday']=c.shift(96-H); G['sameTimeWk']=c.shift(672-H); G['useNow']=d.use
    k=T.notna()&G.co2.notna(); A,B=G[k],T[k]; cu=A.index[int(.7*len(A))].normalize(); a,b=A.index<cu,A.index>=cu
    m=HistGradientBoostingRegressor(loss='squared_error',max_iter=300,learning_rate=.04,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=5,random_state=0).fit(A[a],B[a]-A[a].co2)
    P=m.predict(A[b])+A[b].co2; per=A[b].co2; wd=(A[b].index.hour>=9)&(A[b].index.hour<21)
    f=lambda u,v:(round(mean_absolute_error(u,v),2),round(mean_squared_error(u,v)**.5,2),round(r2_score(u,v),3))
    print('H',H/4,'h n',int(b.sum()),'persist',f(B[b],per),'gbm',f(B[b],P),'| daytime persist',f(B[b][wd],per[wd]),'gbm',f(B[b][wd],P[wd]))
    R[f'co2_{H//4}h']={'n_test':int(b.sum()),'persist':f(B[b],per),'gbm':f(B[b],P)}
json.dump({'quality':q,'rows':len(X),'train':int(tr.sum()),'test':int(te.sum()),'test_from':str(cut),'results':R},open('metrics.json','w'),indent=2,default=float)

from sklearn.metrics import silhouette_score
D=pd.DataFrame({'co2':d.in_co2,'temp':d.in_temp,'comp':d.computer,'lf':d.lightfan,'ac':d.ac}).dropna(); Z=StandardScaler().fit_transform(D)
rng=np.random.default_rng(0); sub=rng.choice(len(Z),4000,replace=False)
for k in range(2,7):
    L=KMeans(k,n_init=10,random_state=0).fit_predict(Z); print('kmeans',k,round(silhouette_score(Z[sub],L[sub]),3), pd.Series(L).value_counts(normalize=True).round(3).tolist())
