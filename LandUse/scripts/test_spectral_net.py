import numpy as np, spectral_net as m
def test_units_round_trip():
    y=np.random.default_rng(0).normal(size=(2,6,3,20,20))*np.array([30,300,5])[None,None,:,None,None]; assert np.allclose(m.inv(m.fwd(y)),y)
def test_countries_never_split():
    c=np.array(["IND"]*30+["USA"]*14+["CHN"]*20+["ZAF"]*4+["DEU"]*3+["BRA"]*5+["AUS"]*4); f=m.country_folds(c)
    assert all(len(set(f[c==k]))==1 for k in set(c)) and set(c[f==0])=={"IND"} and set(f)=={0,1,2,3,4}
def test_border_buffer():
    lat=np.array([10.,11.,40.]); lon=np.array([78.,78.,0.]); assert list(m.near_test(lat,lon,np.array([True,False,False])))==[True,True,False]
def test_scores_perfect_and_flat():
    g=np.random.default_rng(1); N=12; Y=g.normal(size=(N,6,3,20,20)).astype(np.float32); D=dict(Y=Y,G=np.ones((N,20,20)),tid=np.arange(N)//2)
    S=m.scores(D,{"SpectralNet":Y.copy(),"flat":np.zeros_like(Y)},{"all":np.ones(6,bool)}); q=S.set_index("model"); assert (q.loc["SpectralNet","R2"]>.999).all() and (q.loc["flat","R2"].abs()<.01).all() and (q.loc["flat","gain_lo"]>.9).all()
