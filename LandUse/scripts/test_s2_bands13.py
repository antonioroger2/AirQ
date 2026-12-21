import numpy as np, pytest, s2_bands13_learn as m
def test_other_year_mean():
    V=np.array([[1.],[3.],[5.],[7.]]); c=np.zeros(4,int); mo=np.ones(4,int); y=np.array([2019,2019,2020,2021])
    assert np.allclose(m.other_year_mean(V,c,mo,y,1)[:,0],[6,6,11/3,3])
def test_wrong_day_is_same_cell_month_other_year():
    g=np.random.default_rng(0); n=5000; c=g.integers(0,20,n); mo=g.integers(1,4,n); y=g.integers(2019,2026,n); w=m.wrong_day(c,mo,y); k=w>=0
    assert k.mean()>.99 and (c[w[k]]==c[k]).all() and (mo[w[k]]==mo[k]).all() and (y[w[k]]!=y[k]).all()
def test_response_recovers_absorption():
    g=np.random.default_rng(1); n=60000; day=g.integers(0,300,n); G=g.normal(size=(n,3)); true=np.array([[-.01,-.005,0],[0,0,0],[0,0,.003]]); L=G@true+g.normal(size=(n,3))*.05
    r={(a,b):(v,l,h) for a,b,v,l,h in m.response(L,G,day,["T1","B2","B3"])}
    assert r["NO2","T1"][1]<-1<r["NO2","T1"][2] and r["NO2","T1"][2]<0 and r["SO2","T1"][1]<0<r["SO2","T1"][2]
def test_ring_mean():
    M=np.arange(25.)[:,None]; o=m.rings(M,(5,5),(1,)); assert o.shape==(25,2) and np.isclose(o[12,1],12)
def test_end_to_end_with_planted_no2(tmp_path, monkeypatch):
    pytest.importorskip("pandas"); g=np.random.default_rng(3); H,W=40,40; N=H*W; names=m.B13+["B1","B9","AOT","WVP"]+["sd_B2","sd_B4","sd_B8","sd_B11","sd_T1"]+["sun_el","sun_az","orbit"]
    days=np.array([y*10000+mo*100+d for y in range(2019,2026) for mo in (1,2,3) for d in (3,9,15,21,27)]); n=60000; day=np.sort(g.choice(days,n)); cell=g.integers(0,N,n)
    base=np.log(.1)+.3*g.normal(size=(N,13)); ga=g.normal(size=(n,3)); L=base[cell]+.05*g.normal(size=(n,1))+.01*g.normal(size=(n,13)); L[:,0]-=.02*ga[:,0]; L[:,1]-=.01*ga[:,0]        # only NO2 leaves a mark, B1 > B2
    X=np.concatenate([np.exp(L),g.random((n,len(names)-14)),cell[:,None]%3],1).astype(np.float32); lv=base[:,3]*3
    D=dict(day=day,cell=cell,X=X,names=names,shape=(H,W),gas=dict(NO2=(20+lv[cell]+3*ga[:,0])*1e-6,SO2=(5+20*ga[:,1])*1e-6,CO=(30+2*ga[:,2])*1e-3),emis=g.random((n,4)).astype(np.float32),emis_d=g.random((n,4)).astype(np.float32),uv=g.random((n,1)).astype(np.float32))
    class Lin:
        def __init__(s,X,y): s.m=np.nanmean(X,0); s.s=np.nanstd(X,0)+1e-6; A=s.t(X); s.b=np.linalg.solve(A.T@A+1e-2*len(A)*np.eye(A.shape[1])*1e-2,A.T@y)
        def t(s,X): return np.c_[np.nan_to_num((X-s.m)/s.s),np.ones(len(X))]
        def predict(s,X): return s.t(X)@s.b
    monkeypatch.setattr(m,"fit",lambda X,y,seed=0,trees=0: Lin(X,y))
    S,R=m.run(D,str(tmp_path),ntrain=20000,ntest=8000,elev=g.random(N)); c=S[S.test=="CHANGE"].set_index(["gas","inputs"])
    assert c.loc[("NO2","that day, 13 bands"),"R2"]>.3 and c.loc[("NO2","that day, 13 bands"),"gain_lo"]>0 and c.loc[("NO2","wrong day"),"R2"]<.05 and c.loc[("NO2","that day, no blue"),"gain_hi"]<0
    assert abs(c.loc[("SO2","that day, 13 bands"),"R2"])<.05
    q=R[(R.variation=="all variation")&(R.gas=="NO2")].set_index("band"); assert q.loc["T1","hi"]<0 and q.loc["T1","pct_per_spread"]<q.loc["B2","pct_per_spread"]<0 and abs(q.loc["B11","pct_per_spread"])<.3
    m.plot(R,str(tmp_path))
