import numpy as np
from data_loader import load_dataset
from quantum_models import feature_map,embed,fidelity,overlap_probability,VariationalClassifier,local_pauli_features

def test_train_split_and_range():
    x,z,y,w=load_dataset('moons')
    assert x.shape==(90,2) and z.shape==(30,2)
    assert np.min(x)>=0 and np.max(z)<=np.pi+1e-8
def test_quantum_fidelity():
    fm=feature_map(2);x=np.array([[.2,.3],[.7,1.2]]);s=embed(x,fm);k=fidelity(s,s)
    assert np.allclose(np.diag(k),1)
    assert np.allclose(k,k.T)
    assert abs(overlap_probability(fm,x[0],x[1])-k[0,1])<1e-9
def test_vqc_probabilities():
    s=embed(np.array([[.2,.3],[.7,1.2]]),feature_map(2));v=VariationalClassifier(2,maxiter=15)
    v.fit(s,np.array([0,1]));p=v.probability(s)
    assert np.all((p>=0)&(p<=1))
    assert v.predict(s).shape==(2,)
def test_projected_features():
    s=embed(np.array([[.2,.3]]),feature_map(2));p=local_pauli_features(s,2)
    assert p.shape==(1,6) and np.max(abs(p))<=1+1e-8


