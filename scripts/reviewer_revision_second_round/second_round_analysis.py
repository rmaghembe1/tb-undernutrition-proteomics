#!/usr/bin/env python3
"""Second-round post hoc sensitivity analysis (aggregate-only).
No network, no changes to historical inputs, no participant-level output.
Methods anchored to the published v1.1.0 scripts and frozen source data.
All exclusions and contrasts specified before fitting; all analyses post hoc.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import warnings
import re
from datetime import datetime, timezone

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

AXIS = 'three_module_core_unique_protein_pc1'
CORE_MODULE = 'three_module_core_score_pc1'
EXTENDED = 'core_plus_redox_unique_protein_pc1'
WEEKS = [0,8,17,26,52]
SEED = 20261130
N_BOOT = 5000
DIRECT = {'ALBU_HUMAN','APOA1_HUMAN','APOA2_HUMAN','APOB_HUMAN','TRFE_HUMAN'}
# Additional named potential secondary target, not asserted to be depleted in these specimens.
# Zhang et al. J Proteome Res 2020, doi:10.1021/acs.jproteome.9b00607.
SECONDARY = {'APOE_HUMAN'}
PUBLIC = {
 'S13_recovery_axis_feature_membership':'9b8cfa70a0d2ebfe2c72a6d07e4465c00735a583',
 'S14_recovery_axis_loadings':'6d6a94fc625da4a915c5fab8f1c87855efadd1bf',
 'S16_recovery_axis_bmi_interaction_models':'6c5a2b4a5e5477faae993e20181270bb11aa4dfd',
 'S17_recovery_axis_validation_summary':'923859505506db5400c9e2f78b1aee1a3046ad60',
}
class Hold(RuntimeError):
    pass

def require(condition, message):
    if not condition:
        raise Hold(message)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def blob(p):
    b=p.read_bytes()
    return hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()

def input_args(parser):
    parser.add_argument('--baseline', required=True, type=Path, help='Authorized participant baseline metadata TSV')
    parser.add_argument('--long', required=True, type=Path, help='Authorized normalized long protein abundance TSV')
    parser.add_argument('--historical-scores', required=True, type=Path, help='Authorized historical participant-visit PC1 scores TSV')
    parser.add_argument('--public-root', required=True, type=Path, help='Repository root containing the four historical public tables')

def preflight(a):
    paths={'baseline':a.baseline,'long':a.long,'historical_scores':a.historical_scores}
    for key,p in paths.items():
        require(p.is_file() and not p.is_symlink(), 'MISSING_OR_UNSAFE_INPUT '+key)
    require(len({p.resolve() for p in paths.values()})==3,'INPUT_ROLE_COLLISION')
    for name,h in PUBLIC.items():
        p=a.public_root/'results/recovery_axis'/('Supplementary_Table_'+name+'.tsv')
        require(p.is_file() and not p.is_symlink() and blob(p)==h,'PUBLIC_BLOB_MISMATCH '+name)
        paths[name]=p
        print('PUBLIC_BLOB_PASS='+name,flush=True)
    return paths

# Historical recipe: standardized protein columns with population SD,
# missing values replaced by the standardized mean (zero), SVD, orientation
# against the retained reference loadings. Never choose by BMI effect.
def axis(X, features, frozen, complete=False):
    v=X.loc[:,features].astype(float)
    missing=int(v.isna().sum().sum())
    sd=v.std(axis=0,ddof=0)
    require(bool((sd>0).all()),'ZERO_OR_INVALID_PROTEIN_SD')
    require(not complete or missing==0,'COMPLETE_FEATURE_VARIANT_HAS_MISSINGNESS')
    z=((v-v.mean(axis=0))/sd).fillna(0.0).to_numpy(float)
    require(bool(np.isfinite(z).all()),'NONFINITE_STANDARDIZED_MATRIX')
    _,s,vt=np.linalg.svd(z,full_matrices=False)
    load=vt[0].copy()
    if float(load @ frozen.loc[features].to_numpy(float))<0: load *= -1
    return {'score':z@load,'load':load,'features':features,'missing':missing,'var':float(s[0]**2/(s@s))}

def pick(df, names):
    def norm(x): return re.sub('[^a-z0-9]+','',str(x).lower())
    for n in names:
        if n in df.columns: return n
    for n in names:
        cand=[x for x in df.columns if norm(x)==norm(n)]
        if len(cand)==1: return cand[0]
    raise Hold('REQUIRED_COLUMN_NOT_FOUND '+','.join(names))

def normalize_group(x):
    s=str(x).strip().lower().replace(' ','')
    if any(k in s for k in ('lt_18_5','lt18.5','<18.5')): return 'BMI_lt_18_5'
    if any(k in s for k in ('ge_18_5','ge18.5','>=18.5')): return 'BMI_ge_18_5'
    raise Hold('UNRECOGNIZED_BMI_GROUP')

def baseline_id(base, ids):
    # Match the historical overlap rule, but require full coverage and a unique row per subject.
    candidates=[]
    for c in base.columns:
        vals=set(base[c].dropna().astype(str))
        if set(ids).issubset(vals): candidates.append(c)
    for c in ['participant_id','participant_id_private','participant','PID','Patient #']:
        if c in candidates: return c
    require(len(candidates)==1,'BASELINE_LINKAGE_AMBIGUOUS')
    return candidates[0]

def fit(d, formula, variant, spec, reml=False, allow_fallback=False):
    require(d[['score','subject_id','timepoint','undernutrition']].notna().all().all(),'MISSING_MODEL_INPUT')
    # Preserve the historical primary estimator; record any warnings and fallback.
    failure=''; warns=[]
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            f=smf.mixedlm(formula,d,groups=d.subject_id,missing='raise').fit(reml=reml,method='lbfgs',maxiter=500,disp=False)
        warns=[x.category.__name__ for x in w]
        if not f.converged: raise RuntimeError('nonconverged')
        fe=f.fe_params.index.tolist()
        cov=f.cov_params().loc[fe,fe]
        require(np.isfinite(f.fe_params).all() and np.isfinite(cov.to_numpy()).all(),'NONFINITE_MODEL')
        kind='MixedLM_REML' if reml else 'MixedLM_ML'
        random_var=float(f.cov_re.iloc[0,0]); resid_var=float(f.scale)
    except Exception as e:
        failure=type(e).__name__
        if not allow_fallback or reml:
            return None,[],{'variant':variant,'spec':spec,'fit':'FAILED','failure':failure,'warnings':';'.join(warns)}
        f=smf.ols(formula,d,missing='raise').fit(cov_type='cluster',cov_kwds={'groups':d.subject_id})
        kind='OLS_cluster_robust_fallback'; fe=f.params.index.tolist(); cov=f.cov_params().loc[fe,fe]
        random_var=np.nan; resid_var=float(f.scale)
    require(int(f.nobs)==150,'MODEL_SAMPLE_COUNT_CHANGED')
    require(np.isfinite(f.params.loc[fe]).all() and np.isfinite(cov.to_numpy()).all(),'NONFINITE_FIXED_EFFECTS')
    inter=[t for t in fe if 'C(timepoint)' in t and ('undernutrition:' in t or ':undernutrition' in t or 'bmi:' in t or ':bmi' in t)]
    joint=np.nan; rank=0; chi=np.nan
    if '*' in formula:
        require(len(inter)==4,'INTERACTION_TERM_COUNT_CHANGED')
        vc=cov.loc[inter,inter].to_numpy(float); rank=int(np.linalg.matrix_rank(vc))
        require(rank==4,'RANK_DEFICIENT_INTERACTION_COVARIANCE')
        b=f.params.loc[inter].to_numpy(float)
        chi=float(b@np.linalg.pinv(vc)@b); joint=float(stats.chi2.sf(chi,rank))
    cis=f.conf_int(); scale=float(d.score.std(ddof=0))
    rows=[]
    for t in fe:
        est=float(f.params[t]); se=float(f.bse[t]); lo,hi=map(float,cis.loc[t])
        require(se>0 and np.isfinite([est,se,lo,hi,float(f.pvalues[t])]).all(),'INVALID_FIXED_EFFECT_INTERVAL')
        rows.append({'variant':variant,'spec':spec,'fit':kind,'term':t,'estimate':est,'se':se,'ci95_low':lo,'ci95_high':hi,'p':float(f.pvalues[t]),'score_sd':scale,'estimate_score_sd':est/scale,'ci95_low_score_sd':lo/scale,'ci95_high_score_sd':hi/scale})
    summary={'variant':variant,'spec':spec,'fit':kind,'formula':formula,'n_participants':30,'n_visits':150,'random_intercept_var':random_var,'residual_var':resid_var,'joint_wald_chi2':chi,'joint_df':rank,'joint_p':joint,'failure':failure,'warnings':';'.join(warns)}
    return f,rows,summary

def close(actual,expected,tol,label):
    print(f'CONTROL {label}: observed={actual:.10g} expected={expected:.10g} tolerance={tol:g}',flush=True)
    require(np.isfinite(actual) and abs(actual-expected)<=tol,'POSITIVE_CONTROL_FAILED '+label)

def compute(paths):
    def read(p):return pd.read_csv(p,sep='\t',low_memory=False)
    long=read(paths['long'])
    base=read(paths['baseline'])
    old=read(paths['historical_scores'])
    s13=read(paths['S13_recovery_axis_feature_membership']); s14=read(paths['S14_recovery_axis_loadings'])
    s16=read(paths['S16_recovery_axis_bmi_interaction_models']);s17=read(paths['S17_recovery_axis_validation_summary'])
    rename={pick(long,opts):target for target,opts in {'subject_id':['participant_id_private','participant_id','participant'],'timepoint':['week','visit_week','timepoint','visit'],'protein':['protein','protein_row_id'],'abundance':['log2_normalized_abundance','abundance','value','intensity'],'bmi_group':['bmi_group','baseline_bmi_group'],'bmi':['bmi','baseline_bmi']}.items()}
    long=long.rename(columns=rename)
    long['subject_id']=long.subject_id.astype(str)
    long['timepoint']=pd.to_numeric(long.timepoint,errors='raise').astype(int)
    long['bmi_group']=long.bmi_group.map(normalize_group)
    long['bmi']=pd.to_numeric(long.bmi,errors='raise')
    long['abundance']=pd.to_numeric(long.abundance,errors='coerce')
    meta=long[['subject_id','timepoint','bmi_group','bmi']].drop_duplicates().sort_values(['subject_id','timepoint']).reset_index(drop=True)
    require(len(meta)==150 and meta.subject_id.nunique()==30 and not meta.duplicated(['subject_id','timepoint']).any(),'SAMPLE_LINKAGE_OR_COUNT_FAILURE')
    require(meta.groupby('subject_id').timepoint.apply(lambda x:sorted(x)==WEEKS).all(),'INCOMPLETE_VISIT_GRID')
    require((meta.groupby('subject_id').bmi_group.nunique()==1).all() and (meta.groupby('subject_id').bmi.nunique()==1).all(),'BMI_NOT_BASELINE_CONSTANT')
    meta['undernutrition']=meta.bmi_group.eq('BMI_lt_18_5').astype(int)
    require((meta.undernutrition==meta.bmi.lt(18.5).astype(int)).all(),'BMI_GROUP_THRESHOLD_DISAGREEMENT')
    require(meta.drop_duplicates('subject_id').undernutrition.sum()==13,'BMI_GROUP_COUNT_CHANGED')
    members=list(dict.fromkeys(s13.loc[s13.axis_family.eq('three_module_core'),'matrix_feature'].astype(str)))
    frozen=s14.loc[s14.component_type.eq(AXIS)].set_index('feature_or_module').pc1_loading.astype(float)
    require(len(members)==36 and len(frozen)==36 and set(members)==set(frozen.index),'FEATURE_SET_MISMATCH')
    require(DIRECT.union(SECONDARY).issubset(members),'EXCLUSION_SET_MISMATCH')
    # Direct target panel intersection independently checked against the full historical list.
    expected=['AFAM','ALBU','APOA1','APOA2','APOA4','APOA5','APOB','APOC1','APOC2','APOC3','APOC4','APOD','APOE','APOF','APOH','APOL1','APOM','CETP','CLUS','IBP3','IBP4','IBP5','IBP6','IGF1','IGF2','LCAT','LEPR','LEP','PLTP','PON1','PON3','RET4','SHBG','TRFE','TTHY','VTDB']
    require(set(members)=={s+'_HUMAN' for s in expected},'PREFERRED_MEMBERSHIP_NOT_EXACT')
    subset=long.loc[long.protein.isin(members)]
    require(not subset.duplicated(['subject_id','timepoint','protein']).any(),'DUPLICATE_PROTEIN_SAMPLE_KEY')
    X=subset.pivot(index=['subject_id','timepoint'],columns='protein',values='abundance').reindex(index=pd.MultiIndex.from_frame(meta[['subject_id','timepoint']]),columns=members)
    require(X.shape==(150,36),'MATRIX_SHAPE_CHANGED')
    b=base.rename(columns={baseline_id(base,meta.subject_id.unique()):'subject_id'}).copy();b['subject_id']=b.subject_id.astype(str)
    b=b[b.subject_id.isin(meta.subject_id)]
    require(len(b)==30 and b.subject_id.nunique()==30,'BASELINE_LINKAGE_NOT_ONE_TO_ONE')
    for target,source,positive in [('smear3plus','spsmear0.adj','3+'),('hard_to_treat','treatcat0.adj','H'),('remox','STUDY','REMOX')]:
        raw=b[pick(b,[source])]; require(raw.notna().all(),'BASELINE_COVARIATE_MISSING '+target)
        b[target]=raw.astype(str).str.strip().str.upper().eq(positive).astype(int)
    for target in ['black','female']:
        b[target]=pd.to_numeric(b[pick(b,[target])],errors='raise'); require(b[target].isin([0,1]).all(),'NONBINARY_COVARIATE '+target)
    require(b.remox.sum()==21,'COHORT_COUNT_CHANGED')
    meta=meta.merge(b[['subject_id','smear3plus','hard_to_treat','remox','black','female']],on='subject_id',how='left',validate='many_to_one',sort=False)
    require(not meta.isna().any().any(),'MISSING_LINKED_METADATA')
    old['subject_id']=old.subject_id.astype(str);old['timepoint']=pd.to_numeric(old.timepoint,errors='raise').astype(int)
    require(len(old)==150 and not old.duplicated(['subject_id','timepoint']).any(),'FROZEN_SCORE_GRID_INVALID')
    old=old.set_index(['subject_id','timepoint']).reindex(X.index)
    require(old[[AXIS,CORE_MODULE,EXTENDED]].notna().all().all(),'FROZEN_SCORE_LINKAGE_FAILURE')
    p36=axis(X,members,frozen)
    require(p36['missing']==134,'PRIMARY_MISSING_COUNT_CHANGED')
    close(p36['var'],0.23989816011306112,1e-9,'primary36_variance')
    require(np.allclose(p36['load'],frozen.loc[members].to_numpy(),rtol=1e-6,atol=1e-8),'FROZEN_LOADINGS_MISMATCH')
    require(np.allclose(p36['score'],old[AXIS].to_numpy(float),rtol=1e-6,atol=1e-7),'FROZEN_PC1_SCORES_MISMATCH')
    close(stats.spearmanr(p36['score'],old[CORE_MODULE]).statistic,0.9569545313125029,1e-9,'historical_module_correlation')
    close(stats.spearmanr(p36['score'],old[EXTENDED]).statistic,0.9641086270500911,1e-9,'historical_extended_correlation')
    # Positive controls before any new exclusion variant is fitted.
    fixed=[];models=[];objects={}
    def run(v,spec,formula,reml=False,fallback=False,required=True):
        d=meta.assign(score=objects[v]['score'])
        f,rows,s=fit(d,formula,v,spec,reml,fallback)
        models.append(s);fixed.extend(rows)
        require(f is not None or not required,'MODEL_FAILED '+v+' '+spec)
        return f,rows,s
    objects['primary36']=p36
    f0,rows0,sm0=run('primary36','interaction_ML','score ~ undernutrition * C(timepoint)')
    f1,rows1,sm1=run('primary36','offset_ML','score ~ undernutrition + C(timepoint)')
    h=s16[(s16.axis==AXIS)&(s16.model_family=='categorical_bmi_group_by_time')]
    require(len(h)==4,'HISTORICAL_INTERACTION_COUNT_CHANGED')
    for wk in WEEKS[1:]:
        key=f'undernutrition:C(timepoint)[T.{wk}]'
        expected=h[h.term.str.endswith(f'[T.{wk}]')].iloc[0]
        close(float(f0.params[key]),-float(expected.estimate),1e-5,f'primary36_week{wk}_estimate')
        close(float(f0.bse[key]),float(expected.std_error),2e-4,f'primary36_week{wk}_se')
    close(float(f1.params['undernutrition']),-1.340,0.001,'primary36_offset')
    close(float(f1.pvalues['undernutrition']),0.0644,0.001,'primary36_offset_p')
    print('FROZEN_PRIMARY_RECONSTRUCTION=PASS',flush=True)
    # Reconstruct prior 34/33 variants; compare the pre-existing variance, rho and joint tests.
    for v,exclude,n,miss,var,rho,jp in [
        ('axis34',{'LEP_HUMAN','LEPR_HUMAN'},34,11,0.24515344825018054,0.9991324058847061,0.7687499803032483),
        ('axis33',{'APOA5_HUMAN','LEP_HUMAN','LEPR_HUMAN'},33,0,0.25114891031746134,0.998830170229788,0.7670188323101984)]:
        ff=[x for x in members if x not in exclude];require(len(ff)==n,'ALTERNATIVE_MEMBERSHIP_FAILURE')
        objects[v]=axis(X,ff,frozen,complete=(n==33));o=objects[v]
        require(o['missing']==miss,'ALTERNATIVE_MISSING_COUNT_CHANGED')
        close(o['var'],var,1e-9,v+'_variance');close(stats.spearmanr(o['score'],p36['score']).statistic,rho,1e-8,v+'_rho')
        _,_,s=run(v,'interaction_ML','score ~ undernutrition * C(timepoint)');close(s['joint_p'],jp,0.001,v+'_joint_p')
        run(v,'offset_ML','score ~ undernutrition + C(timepoint)',fallback=True)
    print('HISTORICAL_ALTERNATIVE_CONTROLS=PASS',flush=True)
    # Predeclared new exclusion analyses. No outcome-based feature selection.
    for v,exclude,n in [('IgY14_direct31',DIRECT,31),('IgY14_direct_plus_ApoE30',DIRECT|SECONDARY,30)]:
        ff=[x for x in members if x not in exclude];require(len(ff)==n,'EXCLUSION_COUNT_FAILURE')
        objects[v]=axis(X,ff,frozen)
        run(v,'interaction_ML','score ~ undernutrition * C(timepoint)',fallback=True)
        run(v,'offset_ML','score ~ undernutrition + C(timepoint)',fallback=True)
    # R2-3: reproduce all five common offsets and report adjustment coefficients.
    for spec,term,est in [('smear','smear3plus',-1.866),('hard','hard_to_treat',-1.648),('both_severity','smear3plus + hard_to_treat',-1.840),('full_measured','smear3plus + hard_to_treat + remox + black + female',-1.422089073047243)]:
        f,_,s=run('primary36','offset_'+spec,'score ~ undernutrition + C(timepoint) + '+term)
        close(float(f.params['undernutrition']),est,0.001,'offset_'+spec)
        if spec=='full_measured':close(float(f.bse['undernutrition']),0.8103234388362045,0.001,'offset_full_se')
    # Optional study-indicator models; matching original covariate coding.
    for v in ('primary36','IgY14_direct31'):
        run(v,'interaction_cohort_ML','score ~ undernutrition * C(timepoint) + remox',fallback=True)
        run(v,'continuous_interaction_cohort_ML','score ~ bmi * C(timepoint) + remox',fallback=True)
        run(v,'offset_cohort_ML','score ~ undernutrition + C(timepoint) + remox',fallback=True)
        run(v,'interaction_REML','score ~ undernutrition * C(timepoint)',reml=True,required=False)
        run(v,'offset_REML','score ~ undernutrition + C(timepoint)',reml=True,required=False)
    constructions=[];loadings=[];changes=[]
    for v,o in objects.items():
        rho=float(stats.spearmanr(o['score'],p36['score']).statistic)
        constructions.append({'variant':v,'n_proteins':len(o['features']),'n_missing_cells':o['missing'],'variance_explained':o['var'],'rho_vs_preferred36':rho,'pearson_r_vs_preferred36':float(stats.pearsonr(o['score'],p36['score']).statistic),'excluded_proteins':';'.join(sorted(set(members)-set(o['features'])))})
        loadings.extend({'variant':v,'protein':k,'loading':float(x)} for k,x in zip(o['features'],o['load']))
        d=meta.assign(score=o['score']);wide=d.pivot(index='subject_id',columns='timepoint',values='score'); groups=d.drop_duplicates('subject_id').set_index('subject_id').undernutrition
        c=[]
        for g in (1,0):
            for wk in WEEKS[1:]:
                vals=(wide.loc[groups[groups==g].index,wk]-wide.loc[groups[groups==g].index,0]).to_numpy(float)
                sd=float(vals.std(ddof=1));require(sd>0,'ZERO_CHANGE_SD')
                c.append({'variant':v,'BMI_group':'BMI_lt_18_5' if g else 'BMI_ge_18_5','week':wk,'n':len(vals),'mean_change':float(vals.mean()),'sd_change':sd,'d_z':float(vals.mean()/sd),'paired_t_p':float(stats.ttest_1samp(vals,0).pvalue)})
        from statsmodels.stats.multitest import multipletests
        q=multipletests([x['paired_t_p'] for x in c],method='fdr_bh')[1]
        for x,y in zip(c,q):x['BH_q_within_variant']=float(y)
        changes.extend(c)
    # Conditional paired-score cluster bootstrap, not full PCA refitting.
    # Unstratified sampling of participants; retain all five visits together.
    groups=[np.flatnonzero(meta.subject_id.to_numpy()==x) for x in meta.subject_id.unique()]
    require(len(groups)==30 and all(len(x)==5 for x in groups),'BOOTSTRAP_CLUSTER_GRID_FAILURE')
    rng=np.random.default_rng(SEED); draws=rng.integers(0,30,size=(N_BOOT,30))
    comparisons={'historical_module_PC1':old[CORE_MODULE].to_numpy(float),'historical_extended54_PC1':old[EXTENDED].to_numpy(float),**{v:o['score'] for v,o in objects.items() if v!='primary36'}}
    bootstrap=[]
    for v,other in comparisons.items():
        rhos=[]
        for draw in draws:
            idx=np.concatenate([groups[j] for j in draw]);r=float(stats.spearmanr(p36['score'][idx],other[idx]).statistic)
            if np.isfinite(r):rhos.append(r)
        require(len(rhos)>=0.99*N_BOOT,'BOOTSTRAP_VALID_REPLICATES_TOO_LOW')
        lo,hi=np.quantile(rhos,[0.025,0.975]);bootstrap.append({'comparison':v,'rho':float(stats.spearmanr(p36['score'],other).statistic),'conditional_cluster_percentile_ci95_low':float(lo),'conditional_cluster_percentile_ci95_high':float(hi),'valid_replicates':len(rhos),'requested_replicates':N_BOOT,'seed':SEED,'unit':'participant_all_five_visits','construction_refitted':False})
    imbalance=[]
    bb=meta.drop_duplicates('subject_id')
    for cov in ['smear3plus','hard_to_treat','remox','black','female']:
        for g in [1,0]:
            sub=bb[bb.undernutrition==g];imbalance.append({'covariate':cov,'BMI_group':'BMI_lt_18_5' if g else 'BMI_ge_18_5','n':len(sub),'n_positive':int(sub[cov].sum()),'proportion':float(sub[cov].mean())})
    return {'construction_summary.tsv':pd.DataFrame(constructions),'protein_loadings.tsv':pd.DataFrame(loadings),'model_summary.tsv':pd.DataFrame(models),'fixed_effects.tsv':pd.DataFrame(fixed),'within_group_paired_changes.tsv':pd.DataFrame(changes),'conditional_cluster_bootstrap.tsv':pd.DataFrame(bootstrap),'baseline_covariate_imbalance.tsv':pd.DataFrame(imbalance)}

def publish(tables,paths,dest):
    require(not dest.exists() and not dest.is_symlink(),'OUTPUT_DESTINATION_ALREADY_EXISTS')
    with tempfile.TemporaryDirectory(prefix='.F15_P2_stage_',dir=dest.parent) as temp:
        stage=Path(temp)/dest.name;stage.mkdir()
        for name,df in tables.items():
            require(not set(df.columns)&{'subject_id','participant_id','sample_id','participant_id_private'},'PRIVATE_OUTPUT_COLUMN')
            df.to_csv(stage/name,sep='\t',index=False,na_rep='NA')
        receipt={'gate':'TBP_SECOND_ROUND_PUBLIC','date_utc':datetime.now(timezone.utc).isoformat(),'status':'COMPUTATION_COMPLETE_PENDING_INDEPENDENT_QA','post_hoc':True,'source_release':'v1.1.0','source_commit':'479918a4514a70abf8c3b159c93202dd0c45e5c3','driver_sha256':sha(Path(__file__)),'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'statsmodels':statsmodels.__version__,'input_sha256':{k:sha(v) for k,v in paths.items()},'direct_exclusions':sorted(DIRECT),'named_potential_secondary_exclusion':sorted(SECONDARY),'secondary_evidence_doi':'10.1021/acs.jproteome.9b00607','secondary_scope':'named ApoE sensitivity; not an exhaustive or study-specific co-depletion map','bootstrap':{'seed':SEED,'n':N_BOOT,'refit_pca':False,'sampling_unit':'participant; five visits retained'},'source_mutation':False,'participant_rows_exported':False,'files':list(tables)}
        (stage/'RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
        (stage/'ANALYSIS_DRIVER.py').write_bytes(Path(__file__).read_bytes())
        manifest=''.join(f'{sha(p)}  {p.name}\n' for p in sorted(stage.iterdir()))
        (stage/'SHA256SUMS.txt').write_text(manifest)
        require(not dest.exists(),'OUTPUT_COLLISION');stage.rename(dest)
    for line in (dest/'SHA256SUMS.txt').read_text().splitlines():
        h,n=line.split('  ',1);require(sha(dest/n)==h,'OUTPUT_HASH_MISMATCH '+n)
    print('\n===== AGGREGATE CONSTRUCTION SUMMARY =====')
    print(tables['construction_summary.tsv'].to_csv(sep='\t',index=False))
    print('===== MODEL SUMMARY =====')
    print(tables['model_summary.tsv'].to_csv(sep='\t',index=False))
    f=tables['fixed_effects.tsv'];print('===== COMMON BMI OFFSETS =====')
    print(f[f.term.eq('undernutrition') & f.spec.str.startswith('offset')].to_csv(sep='\t',index=False))
    print('===== CONDITIONAL CLUSTER BOOTSTRAP =====');print(tables['conditional_cluster_bootstrap.tsv'].to_csv(sep='\t',index=False))
    print('===== BASELINE COVARIATE IMBALANCE =====');print(tables['baseline_covariate_imbalance.tsv'].to_csv(sep='\t',index=False))
    print('OUTPUT_DIRECTORY='+str(dest));print('PARTICIPANT_ROWS_EXPORTED=NO');print('FINAL_STATUS=PASS_PUBLIC_COMPUTATION_PENDING_QA')

def main():
    global np,pd,scipy,stats,smf,statsmodels
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True);group.add_argument('--preflight',action='store_true');group.add_argument('--execute',action='store_true')
    input_args(parser)
    parser.add_argument('--out', required=True, type=Path, help='New aggregate-only result directory; must not exist')
    a=parser.parse_args()
    dest=a.out
    require(dest.parent.is_dir() and not dest.parent.is_symlink(),'OUTPUT_PARENT_NOT_EXISTING_DIRECTORY')
    print('GATE=TBP_SECOND_ROUND_PUBLIC_ANALYSIS');print('MODE='+('EXECUTE_AGGREGATE_ONLY' if a.execute else 'READONLY_NO_MODELS'));print('NETWORK=NO')
    paths=preflight(a)
    require(not dest.exists() and not dest.is_symlink(),'OUTPUT_DESTINATION_ALREADY_EXISTS')
    import numpy as np
    import pandas as pd
    import scipy
    from scipy import stats
    import statsmodels
    import statsmodels.formula.api as smf
    print('ENVIRONMENT='+json.dumps({'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'statsmodels':statsmodels.__version__}),flush=True)
    print('DIRECT_EXCLUSIONS='+','.join(sorted(DIRECT)));print('NAMED_SECONDARY_EXCLUSION='+','.join(sorted(SECONDARY)))
    if a.preflight:
        print('MODELS_FITTED=0');print('PROJECT_FILES_MODIFIED=0');print('FINAL_STATUS=PASS_PUBLIC_PREFLIGHT');return
    input_hashes={k:sha(v) for k,v in paths.items()}
    tables=compute(paths)
    # Revalidate source identities after computation, before writing outputs.
    after=preflight(a);require(paths==after and {k:sha(v) for k,v in after.items()}==input_hashes,'INPUT_BYTES_CHANGED')
    publish(tables,paths,dest)

if __name__=='__main__':
    try:main()
    except Hold as e:
        print('FINAL_STATUS=HOLD '+str(e),file=sys.stderr);sys.exit(2)
    except Exception as e:
        # Do not print arbitrary input rows or participant identifiers in errors.
        import traceback
        f=traceback.extract_tb(e.__traceback__)[-1]
        print(f'FINAL_STATUS=HOLD_UNEXPECTED_{type(e).__name__} line={f.lineno} function={f.name}',file=sys.stderr);sys.exit(3)
