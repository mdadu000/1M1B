"""Repeatable benchmarks; all figures and reported metrics are produced by actual runs."""
import json,time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from data_loader import load_dataset
from quantum_models import (feature_map, embed, fidelity, overlap_circuit, overlap_probability,
                            kernel_alignment, local_pauli_features, QuantumKernelClassifier, VariationalClassifier)
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError

def score(name, predictor, x, y, elapsed):
    start=time.perf_counter(); pred=predictor(x)
    return {'model':name,'accuracy':float(accuracy_score(y,pred)),
            'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
            'train_seconds':round(elapsed,4),'predict_seconds':round(time.perf_counter()-start,4),
            'confusion_matrix':confusion_matrix(y,pred,labels=[0,1]).tolist()}

def figure(path):
    plt.tight_layout();plt.savefig(path,dpi=140,bbox_inches='tight');plt.close()

def benchmark(name,out,seed,maxiter):
    x,z,y,w=load_dataset(name,seed); fm=feature_map(x.shape[1])
    a=embed(x,fm); b=embed(z,fm)
    metrics={'train_size':len(x),'test_size':len(z),'qubits':x.shape[1],
             'bandwidth':.6,'kernel_target_alignment':kernel_alignment(fidelity(a,a),y),
             'same_point_overlap':overlap_probability(fm,x[0],x[0]),
             'first_pair_overlap':overlap_probability(fm,x[0],x[1]),
             'first_pair_direct_fidelity':float(fidelity(a[:1],a[1:2])[0,0]),'models':[]}
    baselines={}
    for k in ('linear','rbf'):
        start=time.perf_counter(); m=SVC(kernel=k,C=5).fit(x,y); elapsed=time.perf_counter()-start
        baselines[k]=m
        metrics['models'].append(score('Classical '+k,m.predict,z,w,elapsed))
    start=time.perf_counter(); q=QuantumKernelClassifier().fit(a,y); elapsed=time.perf_counter()-start
    metrics['models'].append(score('QSVC (exact fidelity)',q.predict,b,w,elapsed))
    start=time.perf_counter(); v=VariationalClassifier(x.shape[1],seed=seed,maxiter=maxiter).fit(a,y);elapsed=time.perf_counter()-start
    metrics['models'].append(score('VQC (exact parity)',v.predict,b,w,elapsed))
    metrics['vqc_initial_loss']=v.loss[0];metrics['vqc_best_loss']=min(v.loss); metrics['vqc_evaluations']=len(v.loss)
    if name=='wine':
        start=time.perf_counter(); px=local_pauli_features(a,x.shape[1]); pz=local_pauli_features(b,x.shape[1])
        m=SVC(kernel='rbf',C=5).fit(px,y)
        metrics['models'].append(score('Projected Pauli RBF',m.predict,pz,w,time.perf_counter()-start))
    order=np.argsort(y); plt.figure(figsize=(6,5));plt.imshow(q.kernel[np.ix_(order,order)],vmin=0,vmax=1,cmap='viridis');plt.colorbar(label='Fidelity');plt.title(name.capitalize()+' training Gram matrix (class sorted)');figure(out/f'{name}_kernel.png')
    plt.figure(figsize=(6,3));plt.plot(v.loss,label='Evaluations',alpha=.6);plt.plot(np.minimum.accumulate(v.loss),label='Best so far');plt.xlabel('Objective evaluation');plt.ylabel('Binary cross entropy');plt.title(name.capitalize()+' VQC training');plt.legend();figure(out/f'{name}_loss.png')
    fig,axs=plt.subplots(1,len(metrics['models']),figsize=(3*len(metrics['models']),3))
    for ax,r in zip(axs,metrics['models']):
        m=np.array(r['confusion_matrix']);ax.imshow(m,cmap='Blues',vmin=0);ax.set_title(r['model'],fontsize=8)
        for i in range(2):
            for j in range(2):ax.text(j,i,str(m[i,j]),ha='center',va='center',color='black')
        ax.set_xlabel('Predicted');ax.set_ylabel('Actual');ax.set_xticks([0,1]);ax.set_yticks([0,1])
    figure(out/f'{name}_confusion.png')
    if x.shape[1]==2:
        xx,yy=np.meshgrid(np.linspace(0,np.pi,30),np.linspace(0,np.pi,30)); grid=np.c_[xx.ravel(),yy.ravel()]; gs=embed(grid,fm)
        fig,axs=plt.subplots(1,3,figsize=(12,4))
        for ax,predictor,inp,title in [(axs[0],baselines['rbf'].predict,grid,'Classical RBF'),(axs[1],q.predict,gs,'QSVC'),(axs[2],v.predict,gs,'VQC')]:
            ax.contourf(xx,yy,predictor(inp).reshape(xx.shape),levels=[-.5,.5,1.5],cmap='coolwarm',alpha=.3)
            ax.scatter(x[:,0],x[:,1],c=y,cmap='coolwarm',s=14,edgecolors='k',linewidths=.2,label='train')
            ax.scatter(z[:,0],z[:,1],c=w,cmap='coolwarm',marker='x',s=25,label='test')
            ax.set_title(title);ax.set_xlim(0,np.pi);ax.set_ylim(0,np.pi)
        figure(out/f'{name}_boundaries.png')
    return metrics

def noise_demo(out,seed,shots=512):
    # Stratified subset keeps the number of noisy hardware-style circuits manageable.
    x,z,y,w=load_dataset('moons',seed)
    _,x,_,y=train_test_split(x,y,test_size=16,random_state=seed,stratify=y)
    _,z,_,w=train_test_split(z,w,test_size=8,random_state=seed,stratify=w)
    fm=feature_map(2); noise=NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(.015,2),['cx'])
    noise.add_all_qubit_readout_error(ReadoutError([[.97,.03],[.03,.97]]))
    sim=AerSimulator(noise_model=noise,max_parallel_threads=2,max_parallel_experiments=1)
    def measured(left,right):
        circuits=[]
        for a in left:
            for b in right:
                qc=overlap_circuit(fm,a,b);qc.measure_all();circuits.append(qc)
        compiled=transpile(circuits,sim,basis_gates=['rz','sx','x','cx'],optimization_level=0,seed_transpiler=seed,num_processes=1)
        job=sim.run(compiled,shots=shots,seed_simulator=seed); result=job.result()
        return np.array([result.get_counts(i).get('00',0)/shots for i in range(len(circuits))]).reshape(len(left),len(right))
    start=time.perf_counter(); k=measured(x,x);kt=measured(z,x);dt=np.diag(measured(z,z))
    k=(k+k.T)/2; diag=np.diag(k); safe=np.maximum(diag,1/shots);ds=np.maximum(dt,1/shots)
    kn=k/np.sqrt(np.outer(safe,safe)); ktn=kt/np.sqrt(np.outer(ds,safe))
    exact=fidelity(embed(x,fm),embed(x,fm)); et=fidelity(embed(z,fm),embed(x,fm))
    def test(k,kt):return float(accuracy_score(w,SVC(kernel='precomputed',C=5).fit(k,y).predict(kt)))
    d={'train_size':len(x),'test_size':len(z),'shots_per_pair':shots,'cx_depolarizing':.015,'readout_flip':.03,
       'mean_noisy_diagonal':float(diag.mean()),'mean_normalized_diagonal':float(np.diag(kn).mean()),
       'ideal_accuracy':test(exact,et),'noisy_accuracy':test(k,kt),'normalized_accuracy':test(kn,ktn),
       'kernel_rmse':float(np.sqrt(np.mean((k-exact)**2))),'runtime_seconds':round(time.perf_counter()-start,3),
       'note':'Small subset; shot noise can produce non-PSD kernels, and diagonal normalization is not guaranteed to improve accuracy.'}
    fig,axs=plt.subplots(1,3,figsize=(9,3))
    for ax,k2,t in zip(axs,[exact,k,kn],['Exact fidelity','Noisy fidelity','Normalized']):ax.imshow(k2,vmin=0,vmax=1,cmap='viridis');ax.set_title(t)
    figure(out/'noise_comparison.png');return d


