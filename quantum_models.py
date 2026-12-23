"""Quantum models using exact Qiskit statevectors and hybrid classical learning."""
import numpy as np
from qiskit.circuit.library import zz_feature_map, real_amplitudes
from qiskit.quantum_info import Statevector, Operator, Pauli
from scipy.optimize import minimize
from sklearn.svm import SVC

def feature_map(n,reps=2):
    return zz_feature_map(n,reps=reps,entanglement='linear')

def embed(x, fmap, bandwidth=.6):
    return np.asarray([Statevector.from_instruction(fmap.assign_parameters(row*bandwidth)).data for row in np.asarray(x)])

def fidelity(a,b):
    return np.abs(a.conj() @ b.T)**2

def overlap_circuit(fmap, a,b, bandwidth=.6):
    # U(b)^dagger U(a); measurement of |00...0> is fidelity
    return fmap.assign_parameters(a*bandwidth).compose(fmap.assign_parameters(b*bandwidth).inverse())

def overlap_probability(fmap,a,b,bandwidth=.6):
    return float(abs(Statevector.from_instruction(overlap_circuit(fmap,a,b,bandwidth)).data[0])**2)

def kernel_alignment(k,y):
    t=(2*y-1); target=np.outer(t,t)
    return float(np.sum(k*target)/(np.linalg.norm(k)*np.linalg.norm(target)))

def local_pauli_features(states,n):
    # Qiskit little-endian labels: rightmost position is qubit 0
    ops=[]
    for j in range(n):
        for p in 'XYZ':
            chars=['I']*n; chars[n-j-1]=p; ops.append(Pauli(''.join(chars)))
    return np.asarray([[float(Statevector(s).expectation_value(op).real) for op in ops] for s in states])

class QuantumKernelClassifier:
    def fit(self,states,y):
        self.states=states; self.kernel=fidelity(states,states)
        self.model=SVC(kernel='precomputed',C=5).fit(self.kernel,y)
        return self
    def predict(self,states):
        return self.model.predict(fidelity(states,self.states))

class VariationalClassifier:
    """RealAmplitudes ansatz optimized by COBYLA; parity is measured exactly."""
    def __init__(self,n,seed=42,maxiter=150,reps=3):
        self.n=n; self.ansatz=real_amplitudes(n,reps=reps,entanglement='linear')
        self.seed=seed; self.maxiter=maxiter; self.loss=[]
        self.parity=np.array([i.bit_count()%2==1 for i in range(2**n)])
    def probability(self, states, weights=None):
        w=self.weights if weights is None else weights
        unitary=Operator(self.ansatz.assign_parameters(w)).data
        evolved=states @ unitary.T
        return np.clip(np.sum(abs(evolved[:,self.parity])**2,axis=1),1e-8,1-1e-8)
    def fit(self,states,y):
        rng=np.random.default_rng(self.seed)
        def objective(w):
            z=self.probability(states,w)
            loss=float(-np.mean(y*np.log(z)+(1-y)*np.log(1-z)));self.loss.append(loss)
            return loss
        res=minimize(objective,rng.uniform(-.3,.3,self.ansatz.num_parameters),method='COBYLA',options={'maxiter':self.maxiter})
        self.weights=res.x; return self
    def predict(self,states):
        return (self.probability(states)>=.5).astype(int)


