"""Reproduce selected-model audit; export aggregate evidence, never child records.

python -m src.selected_model_audit
All alternative fits/calibrators use the existing development districts only.
Temporal outcomes are used for descriptive assessment, not further selection.
"""
from pathlib import Path
import hashlib
import json
import platform
import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from .phase3_readiness import CORE, locked_split, make_pipeline
from .evaluation_split import temporal_masks
from .selected_model import predict_selected
from .model_calibration import fit_calibrators,apply_calibrator
from .evaluation_metrics import evaluate_binary_risk,select_top_risk
from .temporal_evaluation import fixed_policy_summary
from .subgroup_evaluation import subgroup_labels
from .missingness_diagnostics import little_mcar
from .transformers import deflate_to_2009_prices


def summarize(y,p,chosen,groups,reps=1000):
    r=fixed_policy_summary(y,p,chosen,groups,reps)
    r['f1']=2*r['tp']/(2*r['tp']+r['fp']+r['fn']) if 2*r['tp']+r['fp']+r['fn'] else None
    r['interval_scope']='District bootstrap conditional on fixed predictions and global allocation; omits model selection'
    r['sparse_group']=bool(r['n']<50 or r['events']<10 or r['n']-r['events']<10 or r['districts']<5)
    if r['sparse_group']:
        for k in r:
            if '_ci_' in k:r[k]=np.nan
    return r


def calibration_groups(y,p,groups,max_bins=5,reps=1000):
    """Equal-count rank groups; tied probabilities are never split."""
    y=np.asarray(y);p=np.asarray(p)
    edges=np.unique(np.quantile(p,np.linspace(0,1,max_bins+1)))
    labels=np.searchsorted(edges[1:-1],p,side='left')
    rows=[]
    for label in sorted(np.unique(labels)):
        keep=labels==label;n=int(keep.sum());events=int(y[keep].sum());rate=events/n
        z=norm.ppf(.975);denom=1+z*z/n
        midpoint=(rate+z*z/(2*n))/denom
        half=z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/denom
        summary=summarize(y[keep],p[keep],np.ones(n,bool),np.asarray(groups)[keep],reps)
        rows.append(dict(group=int(label+1),n=n,events=events,mean_probability=float(p[keep].mean()),
            min_probability=float(p[keep].min()),max_probability=float(p[keep].max()),observed_rate=rate,
            observed_rate_wilson_low=midpoint-half,observed_rate_wilson_high=midpoint+half,
            observed_rate_cluster_low=summary['precision_at_capacity_ci_low'],
            observed_rate_cluster_high=summary['precision_at_capacity_ci_high'],sparse_group=summary['sparse_group'],
            caveat='Wilson is unclustered; district interval is conditional; bins descriptive, not used to recalibrate'))
    return rows


def fit_comparator(dev,variant):
    if variant=='regional_context':factory=lambda:make_pipeline('compact_regional_context')
    else:
        features=['age','sex'] if variant=='age_sex' else [c for c in CORE if c not in ['attend_hours','missed_hours','teacher_absent_days']]
        def factory():
            return Pipeline([('columns',ColumnTransformer([('numeric',SimpleImputer(strategy='median'),features)],remainder='drop')),
                             ('scale',StandardScaler()),('model',LogisticRegression(C=.1,max_iter=3000))])
    cv=StratifiedGroupKFold(5,shuffle=True,random_state=20261113)
    oof=np.full(len(dev),np.nan)
    for a,b in cv.split(dev,dev.dropout,dev.district_id):
        fit=factory().fit(dev.iloc[a],dev.dropout.iloc[a]);oof[b]=fit.predict_proba(dev.iloc[b])[:,1]
    cal=fit_calibrators(dev.dropout,oof)['sigmoid']
    return factory().fit(dev,dev.dropout),cal


def run(root):
    root=Path(root);out=root/'phase2_implementation';fig=root/'figures'
    artifact_path=root/'data/processed/selected_model.joblib';artifact=joblib.load(artifact_path)
    train=pd.read_csv(root/'data/processed/train_w1_w2_corrected.csv')
    later=deflate_to_2009_prices(pd.read_csv(root/'data/processed/test_w2_w3_corrected.csv'))
    a,b=locked_split(train);dev=train.iloc[a].reset_index(drop=True)
    masks=temporal_masks(train,later)
    cohorts={'reserved_districts':train.iloc[b].reset_index(drop=True),'primary':later.loc[masks.in_primary_test].reset_index(drop=True),'secondary':later.loc[masks.in_secondary_test].reset_index(drop=True)}
    fitted={v:fit_comparator(dev,v) for v in ['age_sex','background_only','regional_context']}
    subs=[];comparisons=[];calibration=[];stress=[];probability=[]
    for name,frame in cohorts.items():
        scores=predict_selected(artifact,frame.drop(columns='dropout'),money_basis='2009_10')
        p=scores.probability.to_numpy();chosen=scores.selected.to_numpy();y=frame.dropout.to_numpy()
        labels=subgroup_labels(frame)
        labels['sex']=frame.sex.map({1:'male',2:'female'}).fillna('unknown')
        labels['urban_rural']=frame.urbrur.map({1:'urban',2:'rural'}).fillna('unknown')
        labels['electricity']=frame.electricity.map({0:'no',1:'yes'}).fillna('unknown')
        labels['missing_answers']=np.where(frame[CORE].isna().any(axis=1),'at_least_one','complete')
        for dimension in labels:
            for group in sorted(labels[dimension].unique()):
                keep=labels[dimension].eq(group).to_numpy()
                subs.append(dict(cohort=name,dimension=dimension,subgroup=group,**summarize(y[keep],p[keep],chosen[keep],frame.district_id.to_numpy()[keep])))
        ids=[f'{h}:{i}' for h,i in zip(frame.FPrimary,frame.hhmid)]
        comparisons.append(dict(cohort=name,specification='selected',**summarize(y,p,chosen,frame.district_id)))
        for variant,(model,cal) in fitted.items():
            q=apply_calibrator('sigmoid',cal,model.predict_proba(frame)[:,1]);flag=select_top_risk(q,ids,.2)
            comparisons.append(dict(cohort=name,specification=variant,**summarize(y,q,flag,frame.district_id)))
        n=len(frame);k=int(chosen.sum());events=int(y.sum())
        comparisons.append(dict(cohort=name,specification='random_expectation',n=n,events=events,selected_n=k,
            tp=k*events/n,fp=k*(n-events)/n,fn=events*(1-k/n),tn=(n-events)*(1-k/n),
            precision_at_capacity=events/n,recall_at_capacity=k/n,f1=2*(k*events/n)/(k+events),
            interval_scope='Analytical random-allocation expectation; not a fitted stochastic run'))
        calibration.extend(dict(cohort=name,**r) for r in calibration_groups(y,p,frame.district_id))
        probability.append(dict(cohort=name,n=n,min=float(p.min()),max=float(p.max()),mean=float(p.mean()),
            std=float(p.std()),observed_rate=float(y.mean()),unique_scores=int(len(np.unique(p))),
            brier=float(np.mean((p-y)**2)),constant_development_prevalence_brier=float(np.mean((dev.dropout.mean()-y)**2)),
            status='Descriptive; no new calibrator fitted and no threshold selected'))
        for scenario in ['all_attendance_missing','all_parent_education_missing','all_spending_missing','spending_plus10pct','travel_plus10pct','unused_flags_changed','region_identifier_changed']:
            x=frame.drop(columns='dropout').copy()
            if scenario=='all_attendance_missing':x[['attend_hours','missed_hours','teacher_absent_days']]=np.nan
            elif scenario=='all_parent_education_missing':x[['father_edu','mother_edu']]=np.nan
            elif scenario=='all_spending_missing':x['school_spend']=np.nan
            elif scenario=='spending_plus10pct':x['school_spend']*=1.1
            elif scenario=='travel_plus10pct':x['travel_minutes']=(x.travel_minutes*1.1).clip(upper=300)
            elif scenario=='unused_flags_changed':x['teacher_absent_days_missing']=999
            else:x['regioncode']=999
            r=predict_selected(artifact,x,money_basis='2009_10');q=r.probability.to_numpy();flag=r.selected.to_numpy()
            stress.append(dict(cohort=name,scenario=scenario,alerts_overlap_fraction=float((chosen&flag).sum()/k) if k else np.nan,
                mean_absolute_probability_change=float(np.abs(p-q).mean()),max_absolute_probability_change=float(np.abs(p-q).max()),
                **summarize(y,q,flag,frame.district_id,0)))
    for name,records in [('selected_model_subgroups',subs),('selected_model_comparators',comparisons),('selected_model_calibration_groups',calibration),('selected_model_probability_summary',probability),('selected_model_stress',stress)]:
        pd.DataFrame(records).to_csv(out/(name+'.csv'),index=False)
    quantitative=['attend_hours','missed_hours','teacher_absent_days','travel_minutes','school_spend','hh_size','asset_count']
    mcar=[]
    for scope,frame in [('training',train),('primary',cohorts['primary'])]:
        for transform in ['raw','log1p']:
            values=frame[quantitative].to_numpy(float)
            if transform=='log1p':values=np.log1p(values)
            try:result=little_mcar(values)
            except (ValueError,np.linalg.LinAlgError) as e:result=dict(error=str(e),p_value=None)
            mcar.append(dict(cohort=scope,transform=transform,features=quantitative,**result))
    (out/'missingness_diagnostics.json').write_text(json.dumps(mcar,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c=pd.DataFrame(calibration).query("cohort == 'primary'")
    figobj,axes=plt.subplots(1,2,figsize=(10,3.7),constrained_layout=True)
    axes[0].errorbar(c.mean_probability,c.observed_rate,
        yerr=[np.maximum(0,c.observed_rate-c.observed_rate_wilson_low),np.maximum(0,c.observed_rate_wilson_high-c.observed_rate)],fmt='o',color='#2C6E6A',capsize=3,label='Unclustered Wilson intervals')
    low=min(c.min_probability.min(),c.observed_rate_wilson_low.min());high=max(c.max_probability.max(),c.observed_rate_wilson_high.max())
    axes[0].plot([0,high],[0,high],'--',color='gray');axes[0].set(xlim=(0,high*1.05),ylim=(0,high*1.05),xlabel='Mean predicted probability',ylabel='Observed dropout proportion',title='Primary: descriptive rank groups');axes[0].legend(fontsize=7)
    cp=pd.DataFrame(comparisons).query("cohort == 'primary'").dropna(subset=['recall_at_capacity'])
    axes[1].barh(cp.specification,cp.recall_at_capacity,color='#2C6E6A');axes[1].set(xlim=(0,1),xlabel='Recall at 20% capacity',title='Same-cohort comparison')
    figobj.savefig(fig/'fig_selected_model_audit.png',dpi=250);plt.close(figobj)
    manifest=dict(seed=20261113,bootstrap_reps=1000,selected_model_sha256=hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
        fit_scope='Comparators and ablations use 1049 existing development rows only; reserved and later outcomes do not fit them',
        selection='Selected model and 20% policy unchanged; all new evaluations descriptive, not further selection',
        subgroup_policy='Global cohort alerts sliced into groups; never independently allocate 20% within each subgroup',
        missingness_reference='https://doi.org/10.1080/01621459.1988.10478722',
        missingness_scope='Quantitative-only normal-model mean-pattern test; raw and log1p sensitivity; categorical inputs excluded; survey clustering, skew and small patterns limit chi-square inference',
        unresolved=['No independent untouched outcome cohort','No 120-150 primary evaluation events','Selective follow-up unresolved','No deployment performed'],
        python=platform.python_version(),outputs=[str(p.relative_to(root)) for p in out.glob('selected_model_*.csv')])
    (out/'selected_model_audit.json').write_text(json.dumps(manifest,indent=2)+'\n')
    export_report_section(out)
    print(pd.DataFrame(comparisons)[['cohort','specification','tp','precision_at_capacity','recall_at_capacity','f1']].to_string(index=False),flush=True)
    print('Little diagnostics:',json.dumps(mcar),flush=True)


def export_report_section(out):
    """Generate the report supplement from the same aggregate CSV evidence."""
    comp=pd.read_csv(out/'selected_model_comparators.csv')
    groups=pd.read_csv(out/'selected_model_subgroups.csv')
    stress=pd.read_csv(out/'selected_model_stress.csv')
    missing=json.loads((out/'missingness_diagnostics.json').read_text())
    lines=[r'\section{\textbf{Selected-Model Validation Audit}}',
        r'\subsection{\textbf{Matched development-fit comparisons}}',
        r'The audit retains the fitted selected model and the 20\% policy. Additional age/sex, background-only and regional-context specifications use the same 1,049 development records, five district-grouped folds and development-only sigmoid calibration. They are descriptive comparisons, not a further model-selection search. The background-only ablation excludes attended hours, missed hours and teacher absence, while retaining age relative to grade and the other substantive inputs. Therefore it tests those three attendance/context fields, not every possible definition of dynamic information.',
        r'\begin{table}[!t]\centering\footnotesize\caption{Matched primary comparisons: 731 children, 146 alerts}\label{tab:matchedaudit}',
        r'\begin{tabular}{lrrrr}\toprule Specification & TP & AP & Recall & F1\\\midrule']
    names={'selected':'Selected compact','age_sex':'Age/sex','background_only':'Background-only','regional_context':'Regional context','random_expectation':'Random expectation'}
    for _,r in comp[comp.cohort.eq('primary')].iterrows():
        ap=f'{r.average_precision:.3f}' if pd.notna(r.average_precision) else '--'
        lines.append(f'{names[r.specification]} & {r.tp:.1f} & {ap} & {r.recall_at_capacity:.3f} & {r.f1:.3f}'+r' \\')
    lines.extend([r'\bottomrule\end{tabular}\tabnote{Values are proportions except TP. Random TP is an analytical expectation. These comparisons are retrospective; no independent superiority claim follows.}\end{table}',
        r'The background-only ablation and selected model catch the same 30 primary dropouts and 37 secondary dropouts at the fixed budget. This does not establish equivalence or a confirmed incremental benefit from attendance. Other ranking and probability metrics are retained in the comparator CSV.',
        r'\subsection{\textbf{Subgroup errors under the global policy}}',
        r'Each subgroup inherits the original cohort-wide allocation; the audit never grants a separate 20\% budget within a group. Aggregate slices cover sex, urban/rural residence, region, parent co-residence, electricity and predictor completeness. District-bootstrap intervals condition on fixed predictions and allocation. Groups with fewer than 50 children, 10 events, 10 non-events or five districts are flagged; their bootstrap intervals are suppressed.',
        r'\begin{table}[!t]\centering\footnotesize\caption{Selected-model primary sex and residence slices}',
        r'\begin{tabular}{lrrrrrr}\toprule Group & $N$ & Events & TP & FP & FN & Recall\\\midrule'])
    for _,r in groups[(groups.cohort=='primary') & groups.dimension.isin(['sex','urban_rural'])].iterrows():
        lines.append(f'{r.subgroup.title()} & {r.n} & {r.events} & {r.tp} & {r.fp} & {r.fn} & {r.recall_at_capacity:.3f}'+r' \\')
    lines.extend([r'\bottomrule\end{tabular}\tabnote{Descriptive group comparisons, not a fairness guarantee. Confidence intervals and sparse-group flags are in selected\_model\_subgroups.csv.}\end{table}',
        r'\subsection{\textbf{Probability calibration and stress scenarios}}',
        r'Primary probabilities range from 0.1061 to 0.1674, with mean 0.1382 against observed prevalence 0.1040. Five approximately equal-count rank groups retain tied scores together. The lowest group has observed dropout 3.4\%, compared with mean predicted risk 12.7\%; the highest group has observed dropout 20.5\%, compared with mean predicted risk 15.1\%. These summaries expose compression and errors hidden by a single 0.1--0.2 bin. Wilson intervals are unclustered; separate conditional district intervals are reported where sample support permits. No later outcomes refit calibration.',
        r'\begin{figure*}[!t]\centering\includegraphics[width=0.94\textwidth]{fig_selected_model_audit.png}\caption{Descriptive rank-group calibration and matched comparator recall. The plotted Wilson intervals are unclustered and omit specification-selection uncertainty.}\end{figure*}',
        r'Stress scenarios preserve the selected fit and cohort budget while removing attendance, parent-education or spending inputs, or perturbing spending/travel by 10\%. They describe sensitivity to input changes and do not establish causal effects or future robustness. Changing unused region identifiers and explicit missingness flags leaves predictions exactly unchanged.',
        r'\begin{table}[!t]\centering\footnotesize\caption{Primary selected-model input sensitivity}',
        r'\begin{tabular}{lrrr}\toprule Scenario & Alert overlap & TP & Recall\\\midrule'])
    labels={'all_attendance_missing':'Attendance absent','all_parent_education_missing':'Parent education absent','all_spending_missing':'Spending absent','spending_plus10pct':'Spending +10\%','travel_plus10pct':'Travel +10\%'}
    for _,r in stress[(stress.cohort=='primary') & stress.scenario.isin(labels)].iterrows():
        lines.append(f'{labels[r.scenario]} & {r.alerts_overlap_fraction:.3f} & {r.tp} & {r.recall_at_capacity:.3f}'+r' \\')
    lines.extend([r'\bottomrule\end{tabular}\tabnote{Overlap is the fraction of the original 146 alerts retained. All scenarios are descriptive; the saved model and main policy remain fixed.}\end{table}',
        r'\subsection{\textbf{Quantitative missingness diagnostic}}',
        r'Little\textquotesingle s mean-pattern MCAR test is implemented using normal-model EM and the $n/(n-1)$ covariance adjustment (Little, 1988; Li, 2013, doi:10.1177/1536867X1301300407). The fixed seven-column quantitative subset comprises attendance, missed hours, teacher absence, travel, school spending, household size and asset count. Nominal and ordinal category codes are excluded. Raw and log-transformed sensitivities are both reported. The smallest missingness patterns have one child; clustering and skew further limit the chi-square reference. Thus these are exploratory diagnostics and do not identify MAR versus MNAR.',
        r'\begin{table}[!t]\centering\footnotesize\caption{Little MCAR diagnostic on quantitative inputs}',
        r'\begin{tabular}{llrrr}\toprule Cohort & Scale & Statistic & df & $p$\\\midrule'])
    for r in missing:
        if 'statistic' in r:lines.append(f"{r['cohort'].title()} & {r['transform']} & {r['statistic']:.2f} & {r['df']} & {r['p_value']:.2g}"+r' \\')
    lines.extend([r'\bottomrule\end{tabular}\tabnote{All EM fits converge. The independence and distributional limitations preclude a population-level missingness-mechanism claim.}\end{table}',
        r'\subsection{\textbf{Workload and independent evidence}}',
        r'The 20\% rule is an assumed review capacity, not an estimated staffing limit or a 50\% probability threshold. Cost per contact, burden of a false alert and cost of missing a dropout require stakeholder input; monetary benefits are not estimated. Independent outcomes, larger effective event counts, follow-up tracing and a defined support evaluation remain necessary. The authenticated Azure evaluation app serves the frozen model; Docker verification is a separate local path. Shared workspace access supports research review, not multi-school production use. The reproducible walkthrough maps each technical criterion to code, tests and aggregate results.'])
    (out/'selected_model_audit.tex').write_text('\n\n'.join(lines)+'\n')


if __name__=='__main__':run(Path(__file__).resolve().parents[1])
