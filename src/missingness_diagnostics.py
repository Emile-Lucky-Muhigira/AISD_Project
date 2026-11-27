"""Little (1988) mean-pattern MCAR diagnostic using normal-model EM estimates.

Reference: doi:10.1080/01621459.1988.10478722.
Use quantitative columns only. The chi-square reference assumes independent
observations and regular normal-model estimation; clustered, skewed survey data
make this an exploratory diagnostic, not proof of MAR, MNAR or MCAR.
"""
import numpy as np
from scipy.stats import chi2


def little_mcar(values, max_iter=2000, tolerance=1e-7):
    x=np.asarray(values,dtype=float)
    if x.ndim!=2 or x.shape[1]<2 or np.isinf(x).any():
        raise ValueError('Supply at least two finite quantitative columns, with NaN gaps.')
    x=x[~np.isnan(x).all(axis=1)]
    if len(x)<3 or np.isnan(x).all(axis=0).any():
        raise ValueError('Insufficient observed data.')
    center=np.nanmean(x,axis=0);scale=np.nanstd(x,axis=0)
    if (scale<=0).any():raise ValueError('Constant columns are not identifiable.')
    x=(x-center)/scale
    patterns={}
    for mask in np.unique(~np.isnan(x),axis=0):
        patterns[tuple(mask)]=x[np.all((~np.isnan(x))==mask,axis=1)]
    n,p=x.shape;mu=np.nanmean(x,axis=0)
    complete=np.where(np.isnan(x),mu,x)
    cov=np.cov(complete,rowvar=False,bias=True)
    converged=False
    for iteration in range(1,max_iter+1):
        total=np.zeros(p);cross=np.zeros((p,p))
        for key,part in patterns.items():
            obs=np.flatnonzero(key);mis=np.flatnonzero(~np.array(key));expected=np.tile(mu,(len(part),1))
            expected[:,obs]=part[:,obs]
            conditional=np.zeros((p,p))
            if len(mis):
                beta=np.linalg.solve(cov[np.ix_(obs,obs)],cov[np.ix_(obs,mis)])
                expected[:,mis]=mu[mis]+(part[:,obs]-mu[obs])@beta
                conditional[np.ix_(mis,mis)]=cov[np.ix_(mis,mis)]-cov[np.ix_(mis,obs)]@beta
            total+=expected.sum(axis=0);cross+=expected.T@expected+len(part)*conditional
        new_mu=total/n;new_cov=cross/n-np.outer(new_mu,new_mu)
        new_cov=(new_cov+new_cov.T)/2
        delta=max(np.max(abs(new_mu-mu)),np.max(abs(new_cov-cov)))
        mu,cov=new_mu,new_cov
        if delta<tolerance:converged=True;break
    if not converged:raise ValueError('Normal-model EM did not converge; no p-value reported.')
    if np.linalg.eigvalsh(cov).min()<=1e-10:raise ValueError('Singular covariance; test not reported.')
    # Little's finite-sample adjustment, n/(n-1), as in Li (2013), eq. 7.
    cov=cov*n/(n-1)
    statistic=0.;observed_dimensions=0;minimum_pattern_n=min(map(len,patterns.values()))
    for key,part in patterns.items():
        obs=np.flatnonzero(key);difference=part[:,obs].mean(axis=0)-mu[obs]
        statistic+=len(part)*float(difference@np.linalg.solve(cov[np.ix_(obs,obs)],difference))
        observed_dimensions+=len(obs)
    df=observed_dimensions-p
    return dict(statistic=statistic,df=df,p_value=float(chi2.sf(statistic,df)) if df>0 else None,
                n=n,columns=p,patterns=len(patterns),minimum_pattern_n=minimum_pattern_n,
                iterations=iteration,converged=converged,covariance_condition=float(np.linalg.cond(cov)),
                covariance_adjustment='EM maximum likelihood covariance multiplied by n/(n-1)',
                interpretation='Exploratory normal-model diagnostic; categorical inputs excluded; not cluster-adjusted; rejection does not distinguish MAR from MNAR')
