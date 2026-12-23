"""Leakage-safe train/test preprocessing for public scikit-learn datasets."""
import numpy as np
from sklearn.datasets import make_moons, make_circles, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA

def load_dataset(name, seed=42):
    if name == 'moons':
        x,y=make_moons(n_samples=120,noise=.15,random_state=seed)
    elif name == 'circles':
        x,y=make_circles(n_samples=120,noise=.10,factor=.5,random_state=seed)
    elif name == 'wine':
        ds=load_wine(); keep=ds.target<2; x,y=ds.data[keep],ds.target[keep]
    else: raise ValueError(name)
    xtr,xte,ytr,yte=train_test_split(x,y,test_size=.25,stratify=y,random_state=seed)
    if name=='wine':
        standard=StandardScaler().fit(xtr)
        xtr,xte=standard.transform(xtr),standard.transform(xte)
        pca=PCA(n_components=4,random_state=seed).fit(xtr)
        xtr,xte=pca.transform(xtr),pca.transform(xte)
    scale=MinMaxScaler(feature_range=(0,np.pi),clip=True).fit(xtr)
    return scale.transform(xtr),scale.transform(xte),ytr,yte


