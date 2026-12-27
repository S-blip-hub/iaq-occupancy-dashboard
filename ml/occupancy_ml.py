"""Occupancy detection and CO2 forecasting on real office sensor data (AR32203 dataset).

Indoor + outdoor testo loggers and energy sub-meters, 15-minute interval, 2023-24.
Label  : room in use = computer or light+fan sub-meter drawing active power (metered, not inferred from CO2).
Split  : strictly by time (train on earlier weeks, test on later weeks never seen).
"""
import json, warnings; import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import *
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")

def fix_energy(col):
    out=[]; prev=None
    for v in col.astype(str):
        c=[]
        if '/' in v: c.append(pd.to_datetime(v,format='%m/%d/%Y %H:%M:%S'))
        else:
            t=pd.Timestamp(v); c.append(t)
            if t.day<=12: c.append(t.replace(month=t.day,day=t.month))
        if prev is None: b=min(c)
        else: b=min(c,key=lambda z:abs((z-prev).total_seconds()-900))
        out.append(b); prev=b
    return pd.DatetimeIndex(out)

def logger(f,pre):
    x=pd.read_excel(f,header=None); x=x[x[1].astype(str).str.match(r'\d\d:\d\d')]
    t=pd.to_datetime(x[0])+pd.to_timedelta(x[1].astype(str).str.slice(0,8))
    y=x[[2,3,5,7]].apply(pd.to_numeric,errors='coerce'); y.columns=[pre+c for c in('co2','temp','rh','ah')]; y.index=pd.DatetimeIndex(t)
    return y[~y.index.duplicated()].sort_index().resample('15min').mean()

def load():
    e=pd.read_excel('energy.xlsx',header=None).iloc[1:]; ix=fix_energy(e[0])
    step=pd.Series(ix).diff().dt.total_seconds()/60
    e=e[[1,2,3,4]].apply(pd.to_numeric,errors='coerce'); e.columns=['computer','plug','ac','lightfan']; e.index=ix
    q={'energy_rows':len(e),'energy_start':str(ix[0]),'energy_end':str(ix[-1]),'share_15min_steps':float((step==15).mean())}
    e=e[~e.index.duplicated()].sort_index().resample('15min').mean()
    i,o=logger('indoor.xlsx','in_'),logger('outdoor.xlsx','out_')
    q.update(indoor_rows=len(i),indoor_start=str(i.index[0]),indoor_end=str(i.index[-1]),outdoor_rows=len(o))
    return i,o,e,q

if __name__=='__main__':
    i,o,e,q=load(); print(json.dumps(q,indent=1)); d=i.join(o,how='left').join(e,how='left')
    m=d.dropna(subset=['computer','lightfan']); print('metered',len(m),m.index[0],m.index[-1])
    for c in ['computer','lightfan','ac','plug']: print(c,m[c].quantile([.05,.25,.5,.75,.9,.95,.99]).round(4).tolist())
    h=m.groupby(m.index.hour)[['computer','lightfan','ac','in_co2']].mean().round(3); print(h.to_string())
    w=m.groupby(m.index.dayofweek)[['computer','lightfan','in_co2']].mean().round(3); print(w.to_string())
    print(np.histogram(m.computer,bins=20)); print(m.groupby(m.index.to_period('M'))[['computer','lightfan','in_co2']].mean().round(3))
