"""Prepare and inspect a small Uwezo compatibility demonstration, without prediction."""
import argparse
import os
import hashlib
import io
import json
from pathlib import Path
import zipfile
import pandas as pd
from .phase3_readiness import CORE
from .data_intake import inspect_source, read_source

ROOT=Path(__file__).resolve().parents[1]
DEMO_DIR=ROOT/'data/processed/uwezo_demo'

def demo_available():
    return os.environ.get('ELIMU_ENABLE_EXTERNAL_DEMO') == '1' and all((DEMO_DIR/name).is_file() for name in ('Uwezo_TZ2017_demo.csv','profile.json'))


def prepare(archive, destination=DEMO_DIR):
    archive=Path(archive);destination=Path(destination)
    with zipfile.ZipFile(archive) as z:
        child=pd.read_csv(z.open('tz17_child_labelled.csv'),dtype=str,keep_default_na=False)
        codes=pd.read_csv(z.open('tz17_child_codes.csv'),dtype=str,keep_default_na=False)
    keys=['vid','hh','sr_no']
    if child.duplicated(keys).any() or codes.duplicated(keys).any():raise ValueError('Child identity keys are not unique.')
    labels=child[keys+['sex']].merge(codes[keys+['sex']],on=keys,validate='one_to_one',suffixes=('_label','_code'))
    if not ((labels.sex_label.eq('Boy')&labels.sex_code.eq('1'))|(labels.sex_label.eq('Girl')&labels.sex_code.eq('2'))).all():
        raise ValueError('Sex coding does not match the verified labelled/coded pair.')
    ages=pd.to_numeric(child.age,errors='coerce')
    mask=ages.between(8,13)&child.enr_ans.eq('In-school')
    eligible=child.loc[mask].copy()
    sample=eligible.sample(n=60,random_state=2017).copy()
    household_keys=sample.vid+':'+sample.hh
    households={k:f'UTZ17-H{i+1:03d}' for i,k in enumerate(sorted(set(household_keys)))}
    result=pd.DataFrame({'household_id':household_keys.map(households),'child_id':[f'UTZ17-C{i+1:03d}' for i in range(len(sample))],
                         'student_age':pd.to_numeric(sample.age).astype(int),'gender':sample.sex}).reset_index(drop=True)
    destination.mkdir(parents=True,exist_ok=True)
    result.to_csv(destination/'Uwezo_TZ2017_demo.csv',index=False)
    profile=dict(dataset='Uwezo Tanzania 2017',source_archive=archive.name,source_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                 source_child_rows=len(child),source_ages_8_13=int(ages.between(8,13).sum()),eligible_in_school_rows=len(eligible),
                 sample_rows=len(result),sampling='60 records sampled without replacement, seed 2017; illustrative, unweighted, not representative',
                 eligibility='Age 8–13 and enr_ans exactly In-school; schooling status used for eligibility only, then excluded',
                 identifiers='New within-demo pseudonyms; original child, household, village, district and region IDs excluded; no crosswalk saved',
                 verified_inputs=['age','sex'],unmapped_inputs=[c for c in CORE if c not in ('age','sex')],
                 translation={'gender':{'Boy':1,'Girl':2}},translation_evidence='All labelled child sex values matched numeric child codes after one-to-one identity join',
                 excluded='Current schooling/dropout status, learning results and all other survey fields are absent from the demo CSV',
                 conclusion='Compatibility demonstration only. No predicted dropout probabilities, priority list or model accuracy is produced.')
    (destination/'profile.json').write_text(json.dumps(profile,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    return profile

def compatibility(text):
    info=inspect_source(text);frame=read_source(text)
    mapping=info['suggestions']
    rows=[]
    for field in CORE:
        source=mapping[field]
        if not source:
            rows.append(dict(field=field,source='',status='Not mapped',available=0))
            continue
        values=frame[source]
        if field=='age':
            numeric=pd.to_numeric(values,errors='coerce')
            valid=numeric.between(8,13)&numeric.mod(1).eq(0)
        elif field=='sex':
            valid=values.fillna('').str.strip().str.lower().isin(['boy','girl','male','female','1','2'])
        else:
            # A familiar name is not evidence of a compatible unit or definition.
            rows.append(dict(field=field,source=source,status='Needs definition and unit review',available=0))
            continue
        rows.append(dict(field=field,source=source,status='Basic value check passed' if valid.all() else 'Invalid or missing values',available=int(valid.sum())))
    issues=[]
    for field in ['FPrimary','hhmid']:
        if not mapping[field]:issues.append('Missing identity mapping: '+field)
    if mapping['FPrimary'] and mapping['hhmid']:
        ids=frame[[mapping['FPrimary'],mapping['hhmid']]]
        if ids.isna().any().any():issues.append('Blank child identity values')
        if ids.duplicated().any():issues.append('Duplicate household/member pairs')
    for field in ('age','sex'):
        row=next(r for r in rows if r['field']==field)
        if row['available']!=len(frame):issues.append(field+': review missing, invalid or unmapped values')
    verified=[r['field'] for r in rows if r['field'] in ('age','sex') and r['available']==len(frame)]
    age_source=mapping.get('age')
    age_counts={str(k):int(v) for k,v in pd.to_numeric(frame[age_source],errors='coerce').value_counts().sort_index().items()} if age_source else {}
    return dict(rows=len(frame),mapping=mapping,features=rows,basic_inputs_checked=len(verified),total_model_inputs=14,
                unmapped_inputs=[r['field'] for r in rows if not r['source']],issues=issues,age_counts=age_counts,
                scoring_allowed=False,probabilities_generated=False,records_saved=False,
                status='Needs data corrections' if issues else 'Harmonization demonstrated · scoring withheld',
                next_steps=['Verify remaining predictors against the Uwezo questionnaire and codebook','Obtain compatible substantive inputs and resolve education, asset and monetary definitions','Evaluate transfer to Tanzania using appropriate independent outcomes'],
                scope='Two basic inputs passing checks is not validation of the Ghana model in Tanzania. No training or prediction is run.')

def load_demo():
    path=DEMO_DIR/'Uwezo_TZ2017_demo.csv'
    if not path.is_file():raise ValueError('Prepare the Uwezo demo locally before packaging this release.')
    profile=json.loads((DEMO_DIR/'profile.json').read_text(encoding='utf-8'))
    return dict(profile=profile,report=compatibility(path.read_text(encoding='utf-8')))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--input',required=True);args=parser.parse_args()
    print(json.dumps(prepare(args.input),indent=2,ensure_ascii=True))
