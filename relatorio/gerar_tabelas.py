#!/usr/bin/env python3
"""Regenera as tabelas do relatório a partir dos CSVs definitivos, sem alterar os dados."""
from pathlib import Path
import argparse, math
import pandas as pd
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('tabelas'));a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
r=a.results/'campanha_final_o3'; e=a.results/'eigenvalues/campanha_final_o3'; m=pd.read_csv(r/'model/full/model_medians.csv'); ext=pd.concat([pd.read_csv(x) for x in (r/'suitesparse').glob('*/*/external_medians.csv')],ignore_index=True); s=pd.read_csv(e/'spectral_medians.csv'); pairs=pd.read_csv(e/'spectral_pairs.csv'); cond=pd.read_csv(e/'spectral_condition.csv'); meta=pd.read_csv(r/'suitesparse/external_matrices_all.csv');growth=pd.read_csv(r/'model/full/model_growth.csv')
def esc(x):return str(x).replace('_',r'\_')
def num(x,n=4):
 if pd.isna(x): return '--'
 return f'{x:.{n}g}'.replace('.',',')
def sci(x,n=2):
 if pd.isna(x):return '--'
 if x==0:return '0'
 a,b=f'{x:.{n}e}'.split('e');return '$'+a.replace('.',',')+r'\,10^{'+str(int(b))+'}$'
def integer(x):return '--' if pd.isna(x) else str(int(x))
def row(*x):return ' & '.join(map(str,x))+r' \\'+'\n'
def table(name,align,headers,lines):
 (a.output/(name+'.tex')).write_text(r'\begin{tabular}{'+align+'}\n'+r'\toprule'+'\n'+row(*headers)+r'\midrule'+'\n'+''.join(lines)+r'\bottomrule'+'\n'+r'\end{tabular}'+'\n')
def label(x):return {'CG':'GC','PCG':'GC','BiCGSTAB':'BiCGSTAB','GMRES':'GMRES'}.get(x,x)
order=['Pres_Poisson','apache1','apache2','boneS01','epb1','epb2','epb3','scircuit']
orig=['Fluidos: pressão','Dif. finitas 3D','Dif. finitas 3D','Osso trabecular 3D','Trocador de calor','Trocador de calor','Trocador de calor','Circuito elétrico']
lines=[]
for name,origin in zip(order,orig):
 z=meta[meta.matrix==name].iloc[0];lines.append(row(esc(name),origin,integer(z.m),integer(z.nnz),num(z.nnz_per_row,4),'SPD' if z.spd_declared else 'NS',integer(z.missing_diagonal+z.zero_diagonal)))
table('matrizes','llrrrcr',['Matriz','Origem','$m$','nnz','nnz/$m$','Tipo','$d_0$'],lines)
def krylov(name,df,key,external=False):
 lines=[]
 for k,g in df.groupby(key,sort=False,observed=True):
  if not isinstance(k,tuple):k=(k,)
  for idx,(_,z) in enumerate(g.iterrows()):
   status={'CONVERGED':'','MAX_ITER':r'$^{*}$','PETSC_NOT_CONVERGED':r'$^{*}$','SKIPPED_JACOBI':r'$^{\dagger}$','RESIDUAL_CHECK_FAILED':r'$^{\ddagger}$'}[z.status]
   it=integer(z.iterations); full=integer(z.bicgstab_full_iterations)
   if full!='--':it += '/'+full
   if status: it+=status
   cols=[esc(k[0]) if idx==0 else '', label(z.method) if idx==0 else '', ('J' if z.preconditioner=='Jacobi' else 'I') if idx==0 else '', 'P' if z.implementation=='Own' else 'B',it,integer(z.matvecs),integer(z.work_vectors),num(z.seconds),sci(z.seconds_per_full_iteration if full!='--' else z.seconds_per_iteration,2),sci(z.true_residual,4),num(z.median_matvec_percentage,3)]
   if external:cols.append(sci(z.error_inf,1))
   lines.append(row(*cols))
  if idx>=1:lines.append(r'\addlinespace[0.8pt]'+'\n')
 table(name,'@{}lllcrrrrrrr'+('r' if external else '')+'@{}',['Matriz' if external else '$N$','Mét.','PC','Impl.','$k[/c]$','$n_A$','$v$','$t$ (s)','$t/j$ (s)','$r$','$f_A$ (\\%)']+(['$e_\\infty$'] if external else []),lines)
base=m.query("group=='baseline'")
for mat,n in [('Poisson','poisson'),('ConvectionDiffusion','cd')]:krylov(n,base[base.matrix==mat],['N','method','preconditioner'])
for ns,n in [(order[:4],'spd'),(order[4:],'nspd')]:
 df=ext[ext.matrix.isin(ns)].copy();df['matrix']=pd.Categorical(df.matrix,categories=ns,ordered=True);df=df.sort_values('matrix',kind='stable');krylov(n,df,['matrix','method','preconditioner'],True)
restart=m.query("preconditioner=='Jacobi' and method=='GMRES' and N in [64,128] and group in ['baseline','restart_required']").sort_values(['matrix','N','restart'],kind='stable')
lines=[]
for k,g in restart.groupby(['matrix','N','restart'],sort=False):
 o=g[g.implementation=='Own'].iloc[0];b=g[g.implementation=='PETSc'].iloc[0];lines.append(row('P' if k[0]=='Poisson' else 'CD',k[1],k[2],integer(o.iterations),integer(b.iterations),integer(o.matvecs),integer(b.matvecs),num(o.seconds),num(b.seconds),integer(o.work_vectors),sci(o.true_residual,4),sci(b.true_residual,4)))
table('restart','ccrrrrrrrrrr',['Prob.','$N$','$\\ell$','$k_P$','$k_B$','$n_{A,P}$','$n_{A,B}$','$t_P$','$t_B$','$v_P$','$r_P$','$r_B$'],lines)
# spectral per selected median run, distinguish rank errors from errors against distinct values
for name,filter_ in [('e1',s.experiment=='E1'),('e2',s.experiment=='E2'),('p8',s.experiment.str.startswith('P8'))]:
 lines=[]
 for _,z in s[filter_].iterrows():
  pp=pairs[pairs.run_id==z.median_run_id];err=pp.nearest_relative_error.max() if z.method=='lanczos' else pp.relative_error.max();meth={'power':'Pot.','inverse_power_CG':'Inv.','lanczos':'Lanczos','dsyevd':'dsyevd'}[z.method];target={'largest':'máx.','smallest':'mín.','all':'todos'}[z.target]
  if name=='e1': lines.append(row(z.N,meth,target,z.iterations,z.matvecs,num(pp.sort_values('rank').iloc[0].theta,10),num(z.median_seconds,5),sci(z.max_residual,4),sci(err),num(z.predicted_updates,5)))
  elif name=='e2':lines.append(row(sci(z.tau,0),z.iterations,z.inner_iterations,z.matvecs,sci(z.max_residual,4),sci(err),num(z.median_seconds*1000,5),'C' if z.status=='CONVERGED' else 'L'))
  else: lines.append(row('Pres.' if z.N==0 else f'P{z.N}',meth,target,z.iterations,z.matvecs,num(z.median_seconds,5),sci(z.max_residual,4),sci(err)))
 if name=='e1':table(name,'rllrrrrrrr',['$N$','Mét.','Alvo','$k$','$n_A$','$\\theta_1$','$t$ (s)','$r_\\lambda$','$e_\\lambda$','$k_{est}$'],lines)
 elif name=='e2':table(name,'rrrrrrrc',['$\\tau$','$k$','$k_{GC}$','$n_A$','$r_\\lambda$','$e_\\lambda$','$t$ (ms)','Estado'],lines)
 else:table(name,'lllrrrrr',['Matriz','Mét.','Alvo','$k$','$n_A$','$t$ (s)','$r_\\lambda$','$e_\\lambda$'],lines)
# each row contains the 5 actual Ritz values in rank order
for name,filter_ in [('e1_values',(s.experiment=='E1')&(s.method=='lanczos')),('e3_values',(s.experiment=='E3')&(s.method=='lanczos')),('p8_values',(s.experiment=='P8_large'))]:
 lines=[]
 for _,z in s[filter_].iterrows():
  pp=pairs[pairs.run_id==z.median_run_id].sort_values('rank'); val=[sci(v,7) if abs(v)<0.001 else num(v,9) for v in pp.theta]; label_='Pres.' if z.N==0 else f'P{z.N}'; t=('J' if z.scaled else 'I') if name=='e3_values' else ('mín.' if z.target=='smallest' else 'máx.');lines.append(row(label_,t,*val))
 table(name,'llrrrrr',['Matriz','PC' if name=='e3_values' else 'Alvo','$\\theta_1$','$\\theta_2$','$\\theta_3$','$\\theta_4$','$\\theta_5$'],lines)
lines=[]
for _,z in cond.iterrows():
 case='Pres.' if z.N==0 else f'P{z.N}'; k=m.query("implementation=='Own' and group=='baseline' and matrix=='Poisson' and N==@z.N and method in ['CG','PCG']") if z.N else ext.query("implementation=='Own' and matrix=='Pres_Poisson' and method in ['CG','PCG']")
 pc='Jacobi' if z.scaled else 'Identity'; k=k[k.preconditioner==pc].iloc[0];lines.append(row(case,'J' if z.scaled else 'I',sci(z.lambda_min,7) if abs(z.lambda_min)<0.001 else num(z.lambda_min,9),num(z.lambda_max,9),num(z.kappa2_est,8),num(math.sqrt(z.kappa2_est),5),integer(k.iterations)))
table('e3','llrrrrr',['Matriz','PC','$\\widehat{\\lambda}_{\\min}$','$\\widehat{\\lambda}_{\\max}$','$\\widehat\\kappa_2$','$\\sqrt{\\widehat\\kappa_2}$','$k_{GC}$'],lines)
# The professor counts complete BiCGSTAB cycles; PETSc only exposes native steps.
growth['count_definition']='native_iterations'
for i,z in growth.query("implementation=='Own' and method=='BiCGSTAB'").iterrows():
 g=m.query("implementation=='Own' and group=='baseline' and method=='BiCGSTAB' and matrix==@z.matrix and preconditioner==@z.preconditioner").sort_values('N')
 x=np.log(g.N.to_numpy(float)); y=np.log(g.bicgstab_full_iterations.to_numpy(float))
 slope, intercept=np.polyfit(x,y,1); pred=slope*x+intercept
 growth.loc[i,['exponent','r_squared','count_definition']]=[slope,1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2),'complete_cycles']
growth.to_csv(a.output/'crescimento_completo.csv',index=False)
# all supplementary configurations preserved in one machine-readable table
pd.concat([m,ext],ignore_index=True).to_csv(a.output/'krylov_completo.csv',index=False)
print('Tabelas geradas:',a.output)
