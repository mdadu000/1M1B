import argparse,json,platform
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import qiskit,qiskit_aer,sklearn
from benchmark_qml import benchmark,noise_demo,figure
from quantum_models import feature_map, overlap_circuit, VariationalClassifier
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=42);parser.add_argument('--maxiter',type=int,default=150)
    parser.add_argument('--shots',type=int,default=512);parser.add_argument('--skip-noise',action='store_true')
    parser.add_argument('--out',default='results');args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    results={'seed':args.seed,'environment':{'python':platform.python_version(),'qiskit':qiskit.__version__,'aer':qiskit_aer.__version__,'scikit_learn':sklearn.__version__},'datasets':{}}
    for n in ['moons','circles','wine']:
        print('Running',n,flush=True);results['datasets'][n]=benchmark(n,out,args.seed,args.maxiter)
        print(n,[(r['model'],round(r['accuracy'],3)) for r in results['datasets'][n]['models']],flush=True)
        (out/'metrics.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    if not args.skip_noise:
        print('Running noisy Aer subset',flush=True); results['noise']=noise_demo(out,args.seed,args.shots)
    (out/'metrics.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    for name,c in [('feature_map',feature_map(2)),('ansatz',VariationalClassifier(2).ansatz),('compute_uncompute',overlap_circuit(feature_map(2),np.array([.2,.4]),np.array([.6,.8])))]:
        chart=str(c.decompose().draw(output='text',fold=120))
        (out/f'{name}.txt').write_text(chart,encoding='utf8')
    print('Complete:',out/'metrics.json',flush=True)
if __name__=='__main__':main()


