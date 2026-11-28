"""Explicit, deterministic schema harmonization; never learns from uploaded outcomes."""
from .intake_limits import MAX_FILE_BYTES
import csv
import hashlib
import io
import json
import re
import numpy as np
import pandas as pd
from .phase3_readiness import CORE

IDENTIFIERS = ['FPrimary', 'hhmid']
ALIASES = {
 'FPrimary':['household_id','household_code','family_id'], 'hhmid':['member_id','child_id','student_id','pupil_id'],
 'age':['student_age','child_age','age_years','age_of_child','age_in_years','child_age_years','completed_age'], 'sex':['gender','child_sex','student_gender'],
 'urbrur':['residence','residence_type','urban_rural'], 'over_age':['overage','years_over_age','age_for_grade_gap'],
 'attend_hours':['attendance_hours','hours_attended','weekly_attendance_hours'],
 'missed_hours':['hours_missed','absence_hours','weekly_missed_hours'],
 'teacher_absent_days':['teacher_absence_days','teacher_days_absent'],
 'travel_minutes':['travel_time','school_travel_minutes','round_trip_minutes'],
 'school_spend':['school_spending','education_spending','annual_school_spending'],
 'asset_count':['household_asset_count','assets_owned'], 'father_edu':['father_education','paternal_education'],
 'mother_edu':['mother_education','maternal_education'], 'hh_size':['household_size','household_members','family_size'],
 'electricity':['has_electricity','electricity_access']}
DESCRIPTIONS = {
 'FPrimary':'Pseudonymous household ID', 'hhmid':'Pseudonymous child/member ID; pair must be unique',
 'age':'Completed years; children aged 8–13 only', 'sex':'1 male, 2 female; or explicit male/female labels',
 'urbrur':'1 urban, 2 rural; or explicit urban/rural labels', 'over_age':'Years above expected age for grade; negative values allowed',
 'attend_hours':'Hours attended during the reference week (0–50)', 'missed_hours':'Hours missed during the reference week (0–50)',
 'teacher_absent_days':'Teacher absence days during the reference month (0–22)',
 'travel_minutes':'School round-trip time in minutes (0–300)', 'school_spend':'Annual school spending in Ghana cedis at the declared price basis',
 'asset_count':'Count using the same ten-item survey asset inventory (0–10)',
 'father_edu':'0 none, 1 primary, 2 middle/JSS, 3 secondary, 4 post-secondary',
 'mother_edu':'0 none, 1 primary, 2 middle/JSS, 3 secondary, 4 post-secondary',
 'hh_size':'Number of household members', 'electricity':'0 no, 1 yes; or explicit yes/no labels'}

def normalize(text):
    return re.sub(r'[^a-z0-9]', '', str(text).casefold())

def read_source(text):
    if not isinstance(text,str) or len(text.encode('utf-8'))>MAX_FILE_BYTES:
        raise ValueError('Choose a CSV smaller than 25 MB.')
    text=text.lstrip('\ufeff')
    try:
        reader=csv.reader(io.StringIO(text),strict=True)
        header=next(reader,[])
        for count,row in enumerate(reader,1):
            if len(row)!=len(header):raise ValueError(f'CSV line {reader.line_num} has {len(row)} cells; expected {len(header)}. Export a consistent table.')
            if count>10000:raise ValueError('Upload between 1 and 10,000 children.')
    except csv.Error as error:
        raise ValueError('Malformed CSV quoting or an oversized cell. Export a clean CSV table.') from error
    if not header or any(not h.strip() for h in header):raise ValueError('Every column needs a nonblank header.')
    if len(set(header))!=len(header):raise ValueError('Duplicate column headers must be corrected first.')
    if len(header)>1000:raise ValueError('Dataset exceeds 1,000 columns. Prepare a subset first.')
    frame=pd.read_csv(io.StringIO(text),dtype=str,keep_default_na=False,skip_blank_lines=False)
    if not 1<=len(frame)<=10000:raise ValueError('Upload between 1 and 10,000 children.')
    return frame.replace(r'^\s*$', np.nan,regex=True)

def inspect_source(text):
    frame=read_source(text)
    suggestions={}
    for target in IDENTIFIERS+CORE:
        candidates=[c for c in frame if normalize(c) in {normalize(target),*(normalize(a) for a in ALIASES.get(target,[]))}]
        suggestions[target]=candidates[0] if len(candidates)==1 else ''
    return dict(columns=list(frame.columns),rows=len(frame),suggestions=suggestions,descriptions=DESCRIPTIONS,
                note='Suggestions use column names only. Confirm meanings, codes and units; names alone do not establish compatibility.')

def harmonize(text,mapping,travel='round_trip_minutes'):
    from .dashboard import validate_csv
    frame=read_source(text)
    if not isinstance(mapping,dict) or set(mapping)!=set(IDENTIFIERS+CORE):raise ValueError('Map every expected field or explicitly mark an optional predictor unavailable.')
    if any(not isinstance(v,str) for v in mapping.values()):raise ValueError('Every mapping must be a source column name or an empty string.')
    sources=[v for v in mapping.values() if v]
    if len(set(sources))!=len(sources):raise ValueError('One source column cannot supply multiple model fields.')
    if any(v not in frame for v in sources):raise ValueError('A mapped source column is no longer present.')
    if not mapping['age']:raise ValueError("Choose the source column containing each child's age in completed years. Age cannot be generated or guessed.")
    if travel not in ('round_trip_minutes','one_way_minutes','round_trip_hours','one_way_hours'):raise ValueError('Declare travel time units and direction.')
    aligned=pd.DataFrame({k:frame[v] if v else pd.Series(np.nan,index=frame.index) for k,v in mapping.items()})
    generated=[key for key in IDENTIFIERS if not mapping[key]]
    source_digest=hashlib.sha256(text.encode()).hexdigest()
    for key in generated:
        prefix='UPLOAD-GROUP' if key=='FPrimary' else 'UPLOAD-CHILD'
        aligned[key]=[f'{prefix}-{source_digest[:16]}-{i+1:05}' for i in range(len(frame))]
    # Convert only unambiguous, documented labels. Numeric codes are never guessed.
    labels={'sex':{'male':1,'female':2,'boy':1,'girl':2},'urbrur':{'urban':1,'rural':2},'electricity':{'yes':1,'no':0,'true':1,'false':0}}
    for field,values in labels.items():
        aligned[field]=aligned[field].map(lambda v:values.get(str(v).strip().lower(),v) if pd.notna(v) else v)
    factor={'round_trip_minutes':1,'one_way_minutes':2,'round_trip_hours':60,'one_way_hours':120}[travel]
    original=aligned.travel_minutes
    numbers=pd.to_numeric(original,errors='coerce')
    if (original.notna() & numbers.isna()).any():raise ValueError('Travel time must contain numbers or blanks.')
    aligned['travel_minutes']=numbers*factor
    checked=validate_csv(aligned.to_csv(index=False))
    if checked[CORE[1:]].notna().sum(axis=1).eq(0).any():raise ValueError('Some rows contain age but no other observed predictors. Supply substantive information before scoring.')
    audit=dict(mapping=mapping,travel_basis=travel,travel_multiplier=factor,discarded_columns=[c for c in frame if c not in sources],
               unavailable_fields=[k for k in CORE if not mapping[k]],generated_identifiers=generated,
               identifier_note='Generated IDs identify upload rows only; household relationships and identity across uploads are not established.' if generated else '',
               source_rows=len(frame),source_sha256=source_digest)
    return checked,audit

def quality_report(frame,artifact,basis,audit=None):
    from .dashboard import FIELDS
    if basis not in ('2009_10','2013_14'):raise ValueError('Declare the spending price basis before checking data.')
    medians=artifact['pipeline'].named_steps['fill'].statistics_
    missing=frame[CORE].isna()
    fields=[dict(field=c,label=FIELDS[c][0],missing=int(missing[c].sum()),median=float(medians[j])) for j,c in enumerate(CORE)]
    warnings=[]
    absent=[c for c in CORE if missing[c].all()]
    if absent:warnings.append('Entirely unavailable predictors: '+', '.join(absent)+'. Every row uses the training median for these fields.')
    heavy=int(missing.sum(axis=1).ge(7).sum())
    if heavy:warnings.append(f'{heavy} children have at least half of the 14 predictors missing. Their ranking depends heavily on median filling.')
    if len(frame)<5:warnings.append('Fewer than five children: the fixed floor(20% × size) policy selects no priority alerts.')
    if audit and audit.get('generated_identifiers'):
        warnings.append('Upload-only IDs generated for: '+', '.join(audit['generated_identifiers'])+'. These are record labels, not recovered identities. Keep this file and row order for consistent labels; changed uploads are not linked automatically.')
        if 'FPrimary' in audit['generated_identifiers']:
            warnings.append('Household membership is unknown. Generated group labels do not indicate that children belong to different households.')
    return dict(rows=len(frame),predictors=14,missing_cells=int(missing.sum().sum()),missing_children=int(missing.any(axis=1).sum()),
                completeness=float(1-missing.to_numpy().mean()),alerts=int(len(frame)*.2),fields=fields,warnings=warnings,
                spending_divisor=174/107.5 if basis=='2013_14' else 1,
                scope='Format compatibility does not establish accuracy in another country, school system or survey period.')

def prepare_upload(data,artifact):
    frame,audit=harmonize(data['csv'],data['mapping'],data.get('travel','round_trip_minutes'))
    basis=data.get('basis','')
    if frame[[c for c in CORE if c not in ('age','sex')]].notna().sum(axis=1).eq(0).any():
        raise ValueError('Only age and sex are available for one or more records. Supply substantive predictors for every child before scoring.')
    quality=quality_report(frame,artifact,basis,audit)
    audit['basis']=basis
    audit['quality']=quality
    digest=hashlib.sha256((frame.to_csv(index=False)+json.dumps(audit,sort_keys=True)).encode()).hexdigest()
    return frame,audit,dict(quality=quality,audit=audit,digest=digest)
