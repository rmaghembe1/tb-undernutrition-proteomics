#!/usr/bin/env python3
"""Independent second-round numerical audit (read-only inputs, aggregate report).
Independent eigen/GLS and rank-based verification; never fit a model.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys

for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
import numpy as np
import pandas as pd
from scipy import stats

AXIS='three_module_core_unique_protein_pc1'
MOD='three_module_core_score_pc1'
EXT='core_plus_redox_unique_protein_pc1'
WEEKS=[0,8,17,26,52]
DIRECT={'ALBU_HUMAN','APOA1_HUMAN','APOA2_HUMAN','APOB_HUMAN','TRFE_HUMAN'}
EXCLUSIONS={'primary36':set(),'axis34':{'LEP_HUMAN','LEPR_HUMAN'},'axis33':{'APOA5_HUMAN','LEP_HUMAN','LEPR_HUMAN'},'IgY14_direct31':DIRECT,'IgY14_direct_plus_ApoE30':DIRECT|{'APOE_HUMAN'}}
TABLES={'construction_summary.tsv':5,'protein_loadings.tsv':164,'model_summary.tsv':24,'fixed_effects.tsv':203,'within_group_paired_changes.tsv':40,'conditional_cluster_bootstrap.tsv':6,'baseline_covariate_imbalance.tsv':10}
PUB={'S13_recovery_axis_feature_membership':'9b8cfa70a0d2ebfe2c72a6d07e4465c00735a583','S14_recovery_axis_loadings':'6d6a94fc625da4a915c5fab8f1c87855efadd1bf','S16_recovery_axis_bmi_interaction_models':'6c5a2b4a5e5477faae993e20181270bb11aa4dfd','S17_recovery_axis_validation_summary':'923859505506db5400c9e2f78b1aee1a3046ad60'}
class Hold(RuntimeError): pass

def need(v,label):
    if not bool(v): raise Hold(label)

def check(a,b,label,rtol=1e-7,atol=1e-9):
    need(np.allclose(np.asarray(a,float),np.asarray(b,float),rtol=rtol,atol=atol,equal_nan=False),label)

def sha(b): return hashlib.sha256(b).hexdigest()
def blob(b): return hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
def read(p):
    need(p.is_file() and not p.is_symlink(),'MISSING_OR_UNSAFE_FILE_'+p.name)
    return p.read_bytes()
def parse(b): return pd.read_csv(io.BytesIO(b),sep='\t',low_memory=False)
def one(d,**kwargs):
    for k,v in kwargs.items():d=d[d[k].eq(v)]
    need(len(d)==1,'NONUNIQUE_AGGREGATE_KEY')
    return d.iloc[0]
def manifest(b):
    out={}
    for line in b.decode().splitlines():
        h,n=line.split('  ',1);need(re.fullmatch('[0-9a-f]{64}',h) is not None and n not in out,'INVALID_MANIFEST')
        out[n]=h
    return out

def audit_bytes(a):
    results=a.results
    m=read(results/'SHA256SUMS.txt'); names=manifest(m)
    need(set(names)==set(TABLES)|{'RECEIPT.json','ANALYSIS_DRIVER.py'},'RESULT_MANIFEST_MEMBER_SET')
    need(set(x.name for x in results.iterdir())==set(names)|{'SHA256SUMS.txt'},'RESULT_DIRECTORY_MEMBER_SET')
    data={n:read(results/n) for n in names}
    for n,h in names.items():need(sha(data[n])==h,'RESULT_HASH_'+n)
    rec=json.loads(data['RECEIPT.json'])
    expected_driver=sha(read(Path(__file__).with_name('second_round_analysis.py')))
    need(sha(data['ANALYSIS_DRIVER.py'])==expected_driver==rec['driver_sha256'],'ANALYSIS_DRIVER_HASH')
    need(rec['gate']=='TBP_SECOND_ROUND_PUBLIC' and rec['status']=='COMPUTATION_COMPLETE_PENDING_INDEPENDENT_QA','RESULT_RECEIPT_IDENTITY')
    need(rec['post_hoc'] is True and rec['participant_rows_exported'] is False and rec['source_mutation'] is False,'RESULT_RECEIPT_SCOPE')
    need(rec['source_commit']=='479918a4514a70abf8c3b159c93202dd0c45e5c3','HISTORICAL_RELEASE_BINDING')
    need(set(rec['direct_exclusions'])==DIRECT and set(rec['named_potential_secondary_exclusion'])=={'APOE_HUMAN'},'EXCLUSIONS')
    need(rec['bootstrap']['seed']==20261130 and rec['bootstrap']['n']==5000 and rec['bootstrap']['refit_pca'] is False,'BOOTSTRAP_CONTRACT')
    need(set(rec['files'])==set(TABLES),'TABLE_INVENTORY')
    t={n:parse(data[n]) for n in TABLES}
    for n,nrows in TABLES.items():
        need(len(t[n])==nrows,'ROW_COUNT_'+n)
        need(not set(t[n].columns)&{'subject_id','participant_id','participant_id_private','sample_id','patient_id','reporter_ion'},'PRIVATE_OUTPUT_HEADER')
    data['SHA256SUMS.txt']=m
    refs={'baseline':read(a.baseline),'long':read(a.long),'historical_scores':read(a.historical_scores)}
    for name,h in PUB.items():
        p=a.public_root/'results/recovery_axis'/('Supplementary_Table_'+name+'.tsv')
        b=read(p);need(blob(b)==h,'PUBLIC_BLOB_'+name);refs[name]=b
    need(set(refs)==set(rec['input_sha256']),'INPUT_ROLE_SET')
    for name,b in refs.items():need(sha(b)==rec['input_sha256'][name],'INPUT_RECEIPT_HASH_'+name)
    print('RESULT_ARTIFACTS=9/9_HASH_PASS; TABLES=7/7_ROW_COUNT_PASS',flush=True)
    print('PRIVATE_INPUT_ROLES=3/3_RECEIPT_HASH_PASS; PUBLIC_BLOBS=4/4_PASS',flush=True)
    return data,t,refs

def col(df,names):
    for n in names:
        if n in df.columns:return n
    norm=lambda n:re.sub('[^a-z0-9]','',str(n).lower())
    for n in names:
        x=[c for c in df.columns if norm(c)==norm(n)]
        if len(x)==1:return x[0]
    raise Hold('REQUIRED_COLUMN_'+names[0])

def metadata(refs):
    long=parse(refs['long'])
    aliases={'subject_id':['participant_id_private','participant_id','participant'],'timepoint':['week','visit_week','timepoint','visit'],'protein':['protein','protein_row_id'],'abundance':['log2_normalized_abundance','abundance','value','intensity'],'bmi_group':['bmi_group','baseline_bmi_group'],'bmi':['bmi','baseline_bmi']}
    long=long.rename(columns={col(long,v):k for k,v in aliases.items()})
    long['subject_id']=long.subject_id.astype(str);long['timepoint']=pd.to_numeric(long.timepoint,errors='raise').astype(int)
    long['bmi']=pd.to_numeric(long.bmi,errors='raise');long['abundance']=pd.to_numeric(long.abundance,errors='coerce')
    meta=long[['subject_id','timepoint','bmi','bmi_group']].drop_duplicates().sort_values(['subject_id','timepoint']).reset_index(drop=True)
    need(len(meta)==150 and meta.subject_id.nunique()==30 and not meta.duplicated(['subject_id','timepoint']).any(),'VISIT_GRID')
    need(meta.groupby('subject_id').timepoint.apply(lambda x:list(x)==WEEKS).all(),'VISIT_ORDER')
    need(meta.groupby('subject_id').bmi.nunique().eq(1).all(),'BASELINE_BMI_CONSTANT')
    meta['undernutrition']=(meta.bmi<18.5).astype(int)
    need(meta.drop_duplicates('subject_id').undernutrition.sum()==13,'BMI_COUNTS')
    keys=pd.MultiIndex.from_frame(meta[['subject_id','timepoint']])
    base=parse(refs['baseline']);ids=set(meta.subject_id)
    cand=[c for c in base.columns if ids.issubset(set(base[c].dropna().astype(str)))]
    preferred=[c for c in ['participant_id','participant_id_private','participant','PID','Patient #'] if c in cand]
    need(bool(preferred) or len(cand)==1,'BASELINE_LINKAGE')
    bc=preferred[0] if preferred else cand[0];base=base.rename(columns={bc:'subject_id'});base.subject_id=base.subject_id.astype(str);base=base[base.subject_id.isin(ids)].copy()
    need(len(base)==30 and base.subject_id.nunique()==30,'BASELINE_UNIQUE')
    for k,s,v in [('smear3plus','spsmear0.adj','3+'),('hard_to_treat','treatcat0.adj','H'),('remox','STUDY','REMOX')]:
        raw=base[col(base,[s])];need(raw.notna().all(),'COVARIATE_MISSING_'+k);base[k]=raw.astype(str).str.strip().str.upper().eq(v).astype(int)
    for k in ['black','female']:
        base[k]=pd.to_numeric(base[col(base,[k])],errors='raise');need(base[k].isin([0,1]).all(),'COVARIATE_BINARY_'+k)
    need(base.remox.sum()==21,'COHORT_COUNT')
    covs=['smear3plus','hard_to_treat','remox','black','female']
    meta=meta.merge(base[['subject_id']+covs],on='subject_id',how='left',validate='many_to_one',sort=False)
    need(meta[covs].notna().all().all(),'COVARIATE_LINKAGE');need(pd.MultiIndex.from_frame(meta[['subject_id','timepoint']]).equals(keys),'ORDER_CHANGED')
    s13=parse(refs['S13_recovery_axis_feature_membership']);s14=parse(refs['S14_recovery_axis_loadings']);members=sorted(s13[s13.axis_family=='three_module_core'].matrix_feature.unique())
    frozen=s14[s14.component_type==AXIS].set_index('feature_or_module').pc1_loading
    need(len(members)==36 and set(members)==set(frozen.index) and DIRECT|{'APOE_HUMAN'}<=set(members),'MEMBERSHIP')
    sub=long[long.protein.isin(members)];need(not sub.duplicated(['subject_id','timepoint','protein']).any(),'PROTEIN_KEY_DUPLICATE')
    X=sub.pivot(index=['subject_id','timepoint'],columns='protein',values='abundance').reindex(index=keys,columns=members)
    need(X.shape==(150,36),'MATRIX_SHAPE')
    old=parse(refs['historical_scores']);old.subject_id=old.subject_id.astype(str);old.timepoint=pd.to_numeric(old.timepoint).astype(int)
    need(len(old)==150 and not old.duplicated(['subject_id','timepoint']).any(),'FROZEN_SCORE_GRID')
    old=old.set_index(['subject_id','timepoint']).reindex(keys);need(old[[AXIS,MOD,EXT]].notna().all().all(),'FROZEN_SCORE_LINKAGE')
    return meta,X,frozen,old

def eigen_pc(frame,ref):
    a=frame.to_numpy(float);mu=np.nanmean(a,axis=0);sd=np.nanstd(a,axis=0,ddof=0)
    need(np.isfinite(sd).all() and (sd>0).all(),'INVALID_FEATURE_SCALE')
    z=(a-mu)/sd;missing=np.isnan(z).sum();z=np.where(np.isnan(z),0,z)
    need(np.isfinite(z).all(),'NONFINITE_FEATURE_MATRIX')
    e,v=np.linalg.eigh(z.T@z);load=v[:,-1]
    if load@ref<0:load=-load
    return z@load,load,float(e[-1]/e.sum()),int(missing)

def design(meta,term):
    if term=='Intercept':return np.ones(len(meta))
    if ':' in term:
        a,b=term.split(':');return design(meta,a)*design(meta,b)
    m=re.fullmatch(r'C\(timepoint\)\[T\.(8|17|26|52)\]',term)
    if m:return meta.timepoint.eq(int(m.group(1))).to_numpy(float)
    need(term in {'undernutrition','bmi','smear3plus','hard_to_treat','remox','black','female'},'UNEXPECTED_FIXED_TERM')
    return meta[term].to_numpy(float)

def gls(meta,score,terms,rv,ev):
    need(rv>0 and ev>0,'INVALID_VARIANCE_COMPONENT')
    D=np.column_stack([design(meta,k) for k in terms]);I=np.eye(5)
    Vinv=np.linalg.inv(ev*I+rv*np.ones((5,5)))
    A=np.zeros((D.shape[1],D.shape[1]));b=np.zeros(D.shape[1])
    for i in range(0,len(meta),5):
        d=D[i:i+5];y=score[i:i+5];A+=d.T@Vinv@d;b+=d.T@Vinv@y
    need(np.linalg.matrix_rank(A)==len(terms),'GLS_RANK')
    return np.linalg.solve(A,b),np.linalg.inv(A)

def rankcorr(a,b):
    x=stats.rankdata(a,axis=-1);y=stats.rankdata(b,axis=-1)
    x=x-x.mean(axis=-1,keepdims=True);y=y-y.mean(axis=-1,keepdims=True)
    return np.sum(x*y,axis=-1)/np.sqrt(np.sum(x*x,axis=-1)*np.sum(y*y,axis=-1))

def bh(p):
    p=np.asarray(p);o=np.argsort(p);n=len(p);q=np.minimum.accumulate((p[o]*n/np.arange(1,n+1))[::-1])[::-1];v=np.empty(n);v[o]=np.minimum(q,1);return v

def verify_results(t,meta,X,frozen,old):
    c=t['construction_summary.tsv'];l=t['protein_loadings.tsv'];scores={}
    for v,drop in EXCLUSIONS.items():
        fs=[x for x in X.columns if x not in drop];score,load,var,miss=eigen_pc(X[fs],frozen.loc[fs].to_numpy())
        scores[v]=score;r=one(c,variant=v);need(r.n_proteins==len(fs) and r.n_missing_cells==miss,'CONSTRUCTION_CENSUS_'+v)
        need(set(str(r.excluded_proteins).split(';'))==drop if drop else pd.isna(r.excluded_proteins),'EXCLUSIONS_'+v)
        check(var,r.variance_explained,'EIGEN_VARIANCE_'+v);a=l[l.variant.eq(v)].set_index('protein');need(a.index.is_unique and set(a.index)==set(fs),'LOADINGS_SET_'+v)
        check(load,a.loc[fs,'loading'],'EIGEN_LOADINGS_'+v);check(rankcorr(score,scores['primary36']),r.rho_vs_preferred36,'RHO_'+v);check(np.corrcoef(score,scores['primary36'])[0,1],r.pearson_r_vs_preferred36,'PEARSON_'+v)
    check(scores['primary36'],old[AXIS],'EIGEN_FROZEN_SCORES',rtol=1e-6,atol=1e-7)
    print('INDEPENDENT_EIGEN_PCA=5/5_PASS',flush=True)
    ms=t['model_summary.tsv'];f=t['fixed_effects.tsv'];need(not ms.duplicated(['variant','spec']).any() and not f.duplicated(['variant','spec','term']).any(),'MODEL_KEYS')
    expected={(v,s) for v in EXCLUSIONS for s in ['interaction_ML','offset_ML']}
    expected|={('primary36','offset_'+s) for s in ['smear','hard','both_severity','full_measured']}
    expected|={(v,s) for v in ['primary36','IgY14_direct31'] for s in ['interaction_cohort_ML','continuous_interaction_cohort_ML','offset_cohort_ML','interaction_REML','offset_REML']}
    need(set(zip(ms.variant,ms.spec))==expected and set(zip(f.variant,f.spec))==expected,'MODEL_SPEC_SET')
    for m in ms.itertuples(index=False):
        need(m.n_participants==30 and m.n_visits==150 and m.fit in ['MixedLM_ML','MixedLM_REML'] and pd.isna(m.failure) and pd.isna(m.warnings),'MODEL_STATUS_'+m.variant+'_'+m.spec)
        a=f[(f.variant==m.variant)&(f.spec==m.spec)];terms=a.term.tolist();s=scores[m.variant]
        need(a.fit.eq(m.fit).all(),'MODEL_FIT_CROSS_TABLE')
        b,cov=gls(meta,s,terms,m.random_intercept_var,m.residual_var);se=np.sqrt(np.diag(cov));z=stats.norm.ppf(.975)
        lab=m.variant+'_'+m.spec
        check(b,a.estimate,'GLS_BETA_'+lab,rtol=1e-6,atol=2e-7);check(se,a.se,'GLS_SE_'+lab,rtol=2e-5,atol=2e-7)
        check(b-z*se,a.ci95_low,'GLS_CI_LOW_'+lab,rtol=2e-5,atol=2e-6);check(b+z*se,a.ci95_high,'GLS_CI_HIGH_'+lab,rtol=2e-5,atol=2e-6)
        check(2*stats.norm.sf(np.abs(b/se)),a.p,'GLS_P_'+lab,rtol=2e-4,atol=2e-6)
        scale=s.std(ddof=0);check(scale,a.score_sd,'SCORE_SD_'+lab);check(a.estimate/scale,a.estimate_score_sd,'STANDARDIZED_EST_'+lab);check(a.ci95_low/scale,a.ci95_low_score_sd,'STANDARDIZED_LOW_'+lab);check(a.ci95_high/scale,a.ci95_high_score_sd,'STANDARDIZED_HIGH_'+lab)
        inter=[i for i,k in enumerate(terms) if ':' in k]
        if inter:
            need(len(inter)==4 and m.joint_df==4,'JOINT_DF_'+lab);bb=b[inter];vv=cov[np.ix_(inter,inter)];w=float(bb@np.linalg.solve(vv,bb));check(w,m.joint_wald_chi2,'WALD_'+lab,rtol=5e-5,atol=1e-7);check(stats.chi2.sf(w,4),m.joint_p,'WALD_P_'+lab,rtol=5e-5,atol=1e-7)
        else:need(m.joint_df==0 and pd.isna(m.joint_p),'NO_INTERACTION_SPEC_'+lab)
    print('INDEPENDENT_GLS_FIXED_EFFECTS_AND_WALD=24/24_PASS',flush=True)
    changes=t['within_group_paired_changes.tsv'];subjects=meta.undernutrition.to_numpy().reshape(30,5)[:,0]
    for v,s in scores.items():
        wide=s.reshape(30,5);rows=[];pvals=[]
        for g,label in [(1,'BMI_lt_18_5'),(0,'BMI_ge_18_5')]:
            for j,wk in enumerate(WEEKS[1:],1):
                r=one(changes,variant=v,BMI_group=label,week=wk);d=wide[subjects==g,j]-wide[subjects==g,0];n=len(d);sd=d.std(ddof=1);mean=d.mean();p=2*stats.t.sf(abs(mean/sd*np.sqrt(n)),n-1)
                need(r.n==n,'PAIRED_N');check([mean,sd,mean/sd,p],[r.mean_change,r.sd_change,r.d_z,r.paired_t_p],'PAIRED_EFFECT_'+v);rows.append(r.BH_q_within_variant);pvals.append(p)
        check(bh(pvals),rows,'PAIRED_BH_'+v)
    print('PAIRED_CHANGE_EFFECTS_AND_BH=40/40_PASS',flush=True)
    imb=t['baseline_covariate_imbalance.tsv'];base=meta.drop_duplicates('subject_id');
    for r in imb.itertuples(index=False):
        need(r.covariate in ['smear3plus','hard_to_treat','remox','black','female'] and r.BMI_group in ['BMI_lt_18_5','BMI_ge_18_5'],'IMBALANCE_KEY');a=base[base.undernutrition.eq(int(r.BMI_group=='BMI_lt_18_5'))][r.covariate];need(len(a)==r.n and a.sum()==r.n_positive,'IMBALANCE_COUNT');check(a.mean(),r.proportion,'IMBALANCE_PROPORTION')
    print('COVARIATE_IMBALANCE=10/10_PASS',flush=True)
    boots=t['conditional_cluster_bootstrap.tsv'];draws=np.random.default_rng(20261130).integers(0,30,size=(5000,30));idx=(draws[:,:,None]*5+np.arange(5)).reshape(5000,150)
    comp={'historical_module_PC1':old[MOD].to_numpy(),'historical_extended54_PC1':old[EXT].to_numpy(),**{k:s for k,s in scores.items() if k!='primary36'}}
    x=scores['primary36'];xr=stats.rankdata(x[idx],axis=1);xr=xr-xr.mean(axis=1,keepdims=True);xn=np.sum(xr*xr,axis=1)
    for k,y in comp.items():
        r=one(boots,comparison=k);need(r.requested_replicates==5000 and r.seed==20261130 and str(r.construction_refitted).lower()=='false' and r.unit=='participant_all_five_visits','BOOTSTRAP_CONTRACT')
        yr=stats.rankdata(y[idx],axis=1);yr=yr-yr.mean(axis=1,keepdims=True);rho=np.sum(xr*yr,axis=1)/np.sqrt(xn*np.sum(yr*yr,axis=1));ok=rho[np.isfinite(rho)];need(len(ok)==r.valid_replicates,'BOOTSTRAP_VALID_N');check(rankcorr(x,y),r.rho,'BOOTSTRAP_POINT');check(np.quantile(ok,[.025,.975]),[r.conditional_cluster_percentile_ci95_low,r.conditional_cluster_percentile_ci95_high],'BOOTSTRAP_INTERVAL_'+k,rtol=1e-7,atol=1e-8)
    print('INDEPENDENT_CONDITIONAL_CLUSTER_BOOTSTRAP=6/6_PASS',flush=True)
    print('\n===== OFFSET SHIFT DIAGNOSTIC =====')
    b0=one(f,variant='primary36',spec='offset_ML',term='undernutrition');diagnostics=[]
    for spec,cov in [('offset_smear','smear3plus'),('offset_hard','hard_to_treat')]:
        b=one(f,variant='primary36',spec=spec,term='undernutrition');g=one(f,variant='primary36',spec=spec,term=cov)
        delta=one(imb,covariate=cov,BMI_group='BMI_lt_18_5').proportion-one(imb,covariate=cov,BMI_group='BMI_ge_18_5').proportion
        observed=float(b0.estimate-b.estimate);pred=float(g.estimate*delta);check(observed,pred,'OFFSET_OMITTED_VARIABLE_IDENTITY',rtol=1e-6,atol=1e-7)
        d={'covariate':cov,'covariate_prevalence_difference':float(delta),'adjusted_covariate_coefficient':float(g.estimate),'covariate_coefficient_ci95':[float(g.ci95_low),float(g.ci95_high)],'unadjusted_minus_adjusted_BMI_offset':observed,'product':pred,'reference_ci_width':float(b0.ci95_high-b0.ci95_low),'adjusted_ci_width':float(b.ci95_high-b.ci95_low)};diagnostics.append(d);print(json.dumps(d),flush=True)
    print('\n===== WEEK 52 PAIRED EFFECTS =====');print(changes[changes.week.eq(52)].to_csv(sep='\t',index=False),flush=True)
    print('OFFSET_SHIFT_IDENTITY=2/2_PASS',flush=True)
    return diagnostics

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',required=True,type=Path)
    p.add_argument('--long',required=True,type=Path)
    p.add_argument('--historical-scores',required=True,type=Path)
    p.add_argument('--public-root',required=True,type=Path)
    p.add_argument('--results',required=True,type=Path)
    p.add_argument('--report',required=True,type=Path,help='New QA JSON outside result directory')
    a=p.parse_args()
    need(not a.report.exists() and not a.report.is_symlink(),'REPORT_EXISTS_NO_OVERWRITE')
    need(a.report.parent.is_dir() and not a.report.resolve().is_relative_to(a.results.resolve()),'REPORT_MUST_BE_OUTSIDE_RESULT_DIRECTORY')
    print('GATE=TBP_SECOND_ROUND_PUBLIC_QA');print('SOURCE_WRITES=NO; MODEL_FITTING=NO; NETWORK=NO')
    data,t,refs=audit_bytes(a);meta,X,frozen,old=metadata(refs);d=verify_results(t,meta,X,frozen,old)
    report={'status':'PASS_PUBLIC_INDEPENDENT_QA','result_manifest_sha256':sha(data['SHA256SUMS.txt']),'eigen_constructions_verified':5,'GLS_models_verified':24,'paired_changes_verified':40,'conditional_bootstrap_intervals_verified':6,'bootstrap_refitted':False,'offset_shift_diagnostics':d,'participant_rows_exported':False,'models_fitted':0}
    with a.report.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2);f.write('\n')
    print('FINAL_STATUS=PASS_PUBLIC_INDEPENDENT_QA')

if __name__=='__main__':
    try:main()
    except Hold as e:print('FINAL_STATUS=HOLD '+str(e),file=sys.stderr);sys.exit(2)
    except Exception as e:
        import traceback
        f=traceback.extract_tb(e.__traceback__)[-1];print(f'FINAL_STATUS=HOLD_UNEXPECTED_{type(e).__name__} line={f.lineno} function={f.name}',file=sys.stderr);sys.exit(3)
