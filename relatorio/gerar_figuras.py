#!/usr/bin/env python3
"""Figuras iniciais do TP2 a partir exclusivamente dos CSVs da campanha final e dos MTX."""
import argparse
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from scipy.io import mmread
from threadpoolctl import threadpool_limits

p = argparse.ArgumentParser()
p.add_argument('--results', type=Path, required=True, help='Pasta results extraída da campanha')
p.add_argument('--matrices', type=Path, required=True, help='ZIP matriz.zip ou pasta resources/matrix')
p.add_argument('--output', type=Path, default=Path('figuras'))
a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
base=a.results/'campanha_final_o3'; model=base/'model/full'; ext=base/'suitesparse'; eig=a.results/'eigenvalues/campanha_final_o3'
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8,'pdf.fonttype':42,'savefig.dpi':300})
methods={'CG':'GC','PCG':'GC','GMRES':'GMRES(30)','BiCGSTAB':'BiCGSTAB'}
order=['Pres_Poisson','apache1','apache2','boneS01','epb1','epb2','epb3','scircuit']
styles={'CG':'C0','PCG':'C0','BiCGSTAB':'C1','GMRES':'C2'}
def save(fig,name):
    fig.savefig(a.output/(name+'.pdf'),bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
def hist(ax,h):
    for (method,pc),g in h.groupby(['method','preconditioner'],sort=False):
        g=g.sort_values('iteration'); y=g.relative_residual.to_numpy(float); y=np.where(y>0,y,np.nan)
        ax.semilogy(g.iteration,y,label=f'{methods[method]} / {"I" if pc=="Identity" else "J"}',color=styles[method],linestyle='-' if pc=='Identity' else '--',linewidth=.9)
    ax.axhline(1e-8,color='0.4',linestyle=':',linewidth=.7); ax.grid(True,which='major',alpha=.2)
def legend(fig,axs):
    entries={}
    for ax in axs:
        h,l=ax.get_legend_handles_labels(); entries.update(zip(l,h))
    fig.legend(entries.values(),entries.keys(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,-.025))
# 1. Exact aggregation of all numerical nonzeros into bins, without point sampling.
metadata=pd.read_csv(ext/'external_matrices_all.csv').set_index('matrix')
fig,axs=plt.subplots(2,4,figsize=(8.0,4.45),layout='constrained')
with threadpool_limits(limits=1):
    z=ZipFile(a.matrices) if a.matrices.is_file() else None
    try:
        for ax,name in zip(axs.flat,order):
            if z:
                with z.open(f'matriz/{name}/{name}.mtx') as f: A=mmread(f).tocoo()
            else:
                path=a.matrices/('SPD' if metadata.loc[name,'spd_declared'] else 'NSPD')/(name+'.mtx'); A=mmread(path).tocoo()
            A.sum_duplicates(); A.eliminate_zeros(); m,n=A.shape
            assert (m,n)==tuple(metadata.loc[name,['m','n']]),name
            assert A.nnz==metadata.loc[name,'numerical_nnz'],(name,A.nnz,metadata.loc[name,'numerical_nnz'])
            bins=600; grid=np.zeros(bins*bins,dtype=np.uint8); grid[(A.row.astype(np.int64)*bins//m)*bins + A.col.astype(np.int64)*bins//n]=1
            ax.imshow(grid.reshape(bins,bins),cmap='binary',vmin=0,vmax=1,interpolation='nearest',extent=(0,n,m,0),rasterized=True)
            ax.set_title(name); ax.set_xticks([0,n]); ax.set_yticks([0,m]); ax.tick_params(labelsize=7,length=2); ax.set_aspect('equal')
    finally:
        if z: z.close()
fig.supxlabel('Índice de coluna'); fig.supylabel('Índice de linha');save(fig,'01_esparsidade')
# 2. Model histories: median-time own execution, N=128, gamma baseline.
h=pd.read_csv(model/'model_history.csv'); med=pd.read_csv(model/'model_medians.csv'); sel=med.query("implementation=='Own' and group=='baseline' and N==128")
keys=['matrix','method','preconditioner','restart','repetition','group','N','gamma']; h=h.merge(sel[keys],on=keys,validate='many_to_one')
fig,axs=plt.subplots(1,2,figsize=(7.8,3.2));
for ax,mat,title in zip(axs,['Poisson','ConvectionDiffusion'],['Poisson','Convecção-difusão ($\\gamma=20$)']):
    hist(ax,h[h.matrix==mat]);ax.set_title(title);ax.set_xlabel('Iteração');ax.set_ylabel('Resíduo relativo')
legend(fig,axs);fig.subplots_adjust(bottom=.25,wspace=.32);save(fig,'02_convergencia_modelos')
# 3. Growth: all baseline own methods, both preconditioners, no extra N=16.
fig,axs=plt.subplots(1,2,figsize=(7.8,3.2)); h=med.query("implementation=='Own' and group=='baseline'")
for ax,mat,title in zip(axs,['Poisson','ConvectionDiffusion'],['Poisson','Convecção-difusão ($\\gamma=20$)']):
    for (method,pc),g in h[h.matrix==mat].groupby(['method','preconditioner'],sort=False):
        g=g.sort_values('N'); counts=g.bicgstab_full_iterations if method=='BiCGSTAB' else g.iterations; ax.loglog(g.N,counts,marker='o',markersize=3,label=f'{methods[method]} / {"I" if pc=="Identity" else "J"}',color=styles[method],linestyle='-' if pc=='Identity' else '--')
    ax.set_title(title);ax.set_xlabel('$N$');ax.set_ylabel('Iterações');ax.set_xticks([32,64,128,256],labels=['32','64','128','256']);ax.xaxis.set_minor_formatter(NullFormatter());ax.grid(True,which='major',alpha=.2)
legend(fig,axs);fig.subplots_adjust(bottom=.25,wspace=.32);save(fig,'03_crescimento_iteracoes')
# 4. External histories, all 38 applicable own configurations; median-time repetitions.
fig,axs=plt.subplots(4,2,figsize=(7.8,8.8));
for ax,name in zip(axs.flat,order):
    folder=ext/('SPD' if metadata.loc[name,'spd_declared'] else 'NSPD')/name
    h=pd.read_csv(folder/'external_history.csv'); medx=pd.read_csv(folder/'external_medians.csv').query("implementation=='Own'"); keys=['matrix','method','preconditioner','repetition']; h=h.merge(medx[keys],on=keys,validate='many_to_one');hist(ax,h);ax.set_title(name);ax.set_xlabel('Iteração');ax.set_ylabel('Resíduo relativo')
legend(fig,axs.flat);fig.subplots_adjust(bottom=.1,hspace=.64,wspace=.32);save(fig,'04_convergencia_externas')
# 5. E2: use error for each actual median-time run and true residual.
s=pd.read_csv(eig/'spectral_medians.csv').query("experiment=='E2'").sort_values('tau');pairs=pd.read_csv(eig/'spectral_pairs.csv'); s=s.merge(pairs.loc[pairs.run_id.isin(s.median_run_id), ['run_id','relative_error']],left_on='median_run_id',right_on='run_id',validate='one_to_one');
fig,axs=plt.subplots(1,2,figsize=(7.8,3.0),layout='constrained')
ax=axs[0];ax.loglog(s.tau,s.max_residual,'o-',label='Resíduo relativo');ax.loglog(s.tau,s.relative_error.where(s.relative_error>0),'s--',label='Erro relativo do autovalor');ax.axhline(1e-8,linestyle=':',color='0.4',label='Tolerância externa');ax.set_xlabel('Tolerância interna $\\tau$');ax.set_ylabel('Resíduo ou erro');ax.legend(frameon=False);ax.grid(True,alpha=.2)
ax=axs[1];ax.semilogx(s.tau,s.median_seconds*1e3,'o-',label='Tempo mediano');bad=s.status!='CONVERGED';ax.scatter(s.tau[bad],s.median_seconds[bad]*1e3,marker='x',s=55,label='Limite externo atingido');ax.set_xlabel('Tolerância interna $\\tau$');ax.set_ylabel('Tempo (ms)');ax.legend(frameon=False);ax.grid(True,alpha=.2);save(fig,'05_tolerancia_interna')
print('Geradas cinco figuras PDF em',a.output)
