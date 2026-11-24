"""Verify current safeguards and quantify requirements for independent evaluation.

Run python -m src.validation_readiness. Exports aggregate evidence only.
An audit cannot turn previously explored records into an untouched holdout.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .phase3_readiness import CORE, locked_split, make_pipeline
from .evaluation_split import temporal_masks


def validate_chronology(training_outcome_wave, evaluation_predictor_wave):
    if training_outcome_wave > evaluation_predictor_wave:
        raise ValueError('Training outcomes occur after evaluation predictors')


def required_children(events, prevalence, observed_fraction=1.):
    if events <= 0 or not 0 < prevalence <= 1 or not 0 < observed_fraction <= 1:
        raise ValueError('Invalid event, prevalence or follow-up assumption')
    return int(np.ceil(events / (prevalence * observed_fraction)))


def run(root):
    root = Path(root)
    out = root / 'phase2_implementation/phase3_readiness'
    train = pd.read_csv(root / 'data/processed/train_w1_w2_corrected.csv')
    later = pd.read_csv(root / 'data/processed/test_w2_w3_corrected.csv')
    a, b = locked_split(train)
    dev = train.iloc[a]
    checks = []
    for variant in ('compact_no_region', 'compact_regional_context'):
        pipe = make_pipeline(variant).fit(dev, dev.dropout)
        encoded = pipe[:-1].transform(dev)
        altered = dev.assign(teacher_absent_days_missing=999, attend_hours_missing=999,
                             father_edu_missing=999, mother_edu_missing=999)
        np.testing.assert_allclose(pipe.predict_proba(dev), pipe.predict_proba(altered))
        assert encoded.shape[1] <= 20
        checks.append(dict(specification=variant, inputs=encoded.shape[1],
                           development_events=int(dev.dropout.sum()),
                           events_per_input=float(dev.dropout.sum()/encoded.shape[1]),
                           explicit_missing_flags_ignored=True, raw_region_identifiers=False))
    masks = temporal_masks(train, later)
    primary = later.loc[masks.in_primary_test]
    assert not set(train.FPrimary) & set(primary.FPrimary)
    assert not set(train.iloc[a].district_id) & set(train.iloc[b].district_id)
    validate_chronology(2, 2)
    blocked = False
    try:
        validate_chronology(3, 2)
    except ValueError:
        blocked = True
    assert blocked
    planning = [dict(target_events=e, assumed_prevalence=p,
                     assumed_observed_fraction=f,
                     children_to_recruit=required_children(e,p,f),
                     interpretation='Expected event yield only; not a power calculation')
                for e in (120,150,300) for p in (.10,.144) for f in (1.,.8)]
    pd.DataFrame(planning).to_csv(out / 'sample_requirements.csv', index=False)
    result = dict(specifications=checks, primary_children=len(primary),
        primary_events=int(primary.dropout.sum()),
        development_children=len(a), reserved_children=len(b),
        reserved_districts=int(train.iloc[b].district_id.nunique()),
        expanding_window_training_rows=len(train)+len(later),
        expanding_window_training_events=int(train.dropout.sum()+later.dropout.sum()),
        expanding_window_independent_evaluation='Requires Wave 4 or independent external outcomes',
        available_transitions=['Wave 1 predictors -> Wave 2 outcomes',
                               'Wave 2 predictors -> Wave 3 outcomes'],
        invalid_chronology_rejected=blocked,
        untouched_holdout_available=False,
        unresolved_baseline_outcomes=1158,
        completed=['Explicit missingness flags excluded', 'Regional context alternative implemented',
                   'Compact specifications below 20 inputs', 'District reservation enforced'],
        data_requirements=['Independent later or external outcomes for expanding-window evaluation',
                           '120-150 observed independent evaluation events',
                           '300 development events with independent evaluation preserved',
                           'New follow-up information to investigate unobserved attrition'],
        input_sha256={n:hashlib.sha256((root/'data/processed'/n).read_bytes()).hexdigest()
                      for n in ('train_w1_w2_corrected.csv','test_w2_w3_corrected.csv')})
    (out/'readiness_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    run(Path(__file__).resolve().parents[1])
