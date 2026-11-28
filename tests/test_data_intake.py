import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.dashboard import Dashboard, synthetic_demo, validate_csv
from src.data_intake import inspect_source, harmonize, prepare_upload, CORE, IDENTIFIERS

class DataIntakeTests(unittest.TestCase):
    def setUp(self):
        self.frame=synthetic_demo()
        self.mapping={k:k for k in IDENTIFIERS+CORE}

    def test_aliases_ambiguity_and_duplicate_headers(self):
        changed=self.frame.rename(columns={'age':'student_age','hh_size':'household_members'})
        info=inspect_source(changed.to_csv(index=False))
        self.assertEqual(info['suggestions']['age'],'student_age')
        self.assertEqual(info['suggestions']['hh_size'],'household_members')
        changed['age']=changed.student_age
        self.assertEqual(inspect_source(changed.to_csv(index=False))['suggestions']['age'],'')
        with self.assertRaisesRegex(ValueError,'Duplicate'):inspect_source('age,age\n8,8')

    def test_mapping_labels_travel_and_identity_strings(self):
        self.frame['FPrimary']='0001'
        self.frame['hhmid']=[f'{n:03}' for n in range(len(self.frame))]
        self.frame['sex']=self.frame.sex.map({1:'male',2:'female'})
        self.frame['electricity']=self.frame.electricity.map({1:'yes',0:'no'})
        self.frame.travel_minutes=1
        aligned,audit=harmonize(self.frame.to_csv(index=False),self.mapping,'one_way_hours')
        self.assertTrue(aligned.travel_minutes.eq(120).all())
        self.assertEqual(aligned.iloc[0].FPrimary,'0001')
        self.assertEqual(aligned.iloc[0].hhmid,'000')
        self.assertEqual(audit['travel_multiplier'],120)

    def test_nonmatching_codes_and_duplicate_mappings_rejected(self):
        for frame in (self.frame.assign(sex='unknown'),self.frame.assign(age='ten'),self.frame.assign(age=np.nan),self.frame.assign(age=19)):
            with self.assertRaises(ValueError):harmonize(frame.to_csv(index=False),self.mapping)
        with self.assertRaisesRegex(ValueError,'source column name'):
            harmonize(self.frame.to_csv(index=False),{**self.mapping,'age':['age']})
        mapping={**self.mapping,'hhmid':'FPrimary'}
        with self.assertRaisesRegex(ValueError,'multiple'):harmonize(self.frame.to_csv(index=False),mapping)
        with self.assertRaises(ValueError):harmonize(self.frame.to_csv(index=False),self.mapping,'unknown')

    def test_unavailable_inputs_explicitly_reported_and_extras_not_saved(self):
        with tempfile.TemporaryDirectory() as d:
            app=Dashboard(database=Path(d)/'reviews.db')
            source=self.frame.assign(contact_email='private@example.invalid').drop(columns='father_edu')
            mapping={**self.mapping,'father_edu':''}
            params=dict(csv=source.to_csv(index=False),mapping=mapping,basis='2013_14',travel='round_trip_minutes')
            before=app.artifact['pipeline'].named_steps['fill'].statistics_.copy()
            aligned,audit,preview=prepare_upload(params,app.artifact)
            self.assertIn('father_edu',audit['unavailable_fields'])
            self.assertEqual(preview['quality']['rows'],60)
            self.assertEqual(preview['quality']['fields'][10]['missing'],60)
            self.assertEqual(preview['quality']['spending_divisor'],174/107.5)
            result=app.create(aligned,'2013_14',metadata=audit)
            with app.connect() as connection:
                stored=connection.execute('SELECT frame FROM cohorts WHERE id=?',(result['id'],)).fetchone()[0]
            self.assertNotIn('private@example.invalid',stored)
            self.assertNotIn('contact_email',stored)
            self.assertEqual(result['provenance']['mapping'],mapping)
            row=result['children'][0]
            self.assertIsNone(row['values']['father_edu'])
            self.assertAlmostEqual(row['processed']['father_edu'],before[10])
            self.assertAlmostEqual(row['processed']['school_spend'],row['values']['school_spend']/(174/107.5))
            np.testing.assert_array_equal(before,app.artifact['pipeline'].named_steps['fill'].statistics_)
            params['travel']='one_way_minutes'
            self.assertNotEqual(prepare_upload(params,app.artifact)[2]['digest'],preview['digest'])

    def test_age_only_records_rejected(self):
        mapping={k:k if k in IDENTIFIERS+['age'] else '' for k in IDENTIFIERS+CORE}
        with self.assertRaisesRegex(ValueError,'no other observed'):harmonize(self.frame.to_csv(index=False),mapping)

    def test_missing_identifiers_generate_stable_unique_record_labels(self):
        source=self.frame.drop(columns=IDENTIFIERS).to_csv(index=False)
        mapping={**self.mapping,'FPrimary':'','hhmid':''}
        aligned,audit=harmonize(source,mapping)
        again,_=harmonize(source,mapping)
        self.assertEqual(audit['generated_identifiers'],IDENTIFIERS)
        self.assertFalse(aligned.duplicated(IDENTIFIERS).any())
        self.assertEqual(aligned.FPrimary.tolist(),again.FPrimary.tolist())
        np.testing.assert_array_equal(aligned[CORE].to_numpy(),self.frame[CORE].to_numpy())
        with tempfile.TemporaryDirectory() as d:
            app=Dashboard(database=Path(d)/'generated.db')
            _,audit,preview=prepare_upload(dict(csv=source,mapping=mapping,basis='2009_10'),app.artifact)
            self.assertTrue(any('Household membership is unknown' in w for w in preview['quality']['warnings']))
            saved=app.create(aligned,'2009_10',metadata=audit)
            reopened=Dashboard(database=app.db).cohort(saved['id'])
            self.assertEqual(reopened['quality']['warnings'],preview['quality']['warnings'])

    def test_one_missing_identifier_preserves_supplied_households(self):
        source=self.frame.drop(columns='hhmid').to_csv(index=False)
        aligned,audit=harmonize(source,{**self.mapping,'hhmid':''})
        self.assertEqual(aligned.FPrimary.tolist(),self.frame.FPrimary.tolist())
        self.assertEqual(audit['generated_identifiers'],['hhmid'])
        self.assertTrue(aligned.hhmid.is_unique)

    def test_age_mapping_cannot_be_generated(self):
        with self.assertRaisesRegex(ValueError,'Age cannot be generated'):
            harmonize(self.frame.to_csv(index=False),{**self.mapping,'age':''})
        source=self.frame.rename(columns={'age':'age_in_years'}).to_csv(index=False)
        self.assertEqual(inspect_source(source)['suggestions']['age'],'age_in_years')

    def test_malformed_csv_cannot_shift_child_fields(self):
        for source in ['age,sex\nextra,10,1\n','age,sex\n10\n','age,sex\n"10,1\n']:
            for reader in (inspect_source,validate_csv):
                with self.assertRaises(ValueError):reader(source)

    def test_mixed_cohort_with_demographics_only_row_is_rejected(self):
        frame=self.frame.copy()
        frame.loc[0,[c for c in CORE if c not in ('age','sex')]]=np.nan
        with tempfile.TemporaryDirectory() as d:
            app=Dashboard(database=Path(d)/'mixed.db')
            with self.assertRaisesRegex(ValueError,'Only age and sex'):
                prepare_upload(dict(csv=frame.to_csv(index=False),mapping=self.mapping,basis='2009_10'),app.artifact)
            with self.assertRaisesRegex(ValueError,'Age and sex alone'):app.create(frame,'2009_10')
            with app.connect() as c:self.assertEqual(c.execute('SELECT COUNT(*) FROM cohorts').fetchone()[0],0)

    def test_tied_display_rank_matches_selected_allocation(self):
        with tempfile.TemporaryDirectory() as d:
            app=Dashboard(database=Path(d)/'reviews.db')
            frame=self.frame.copy()
            for field in CORE:frame[field]=self.frame.iloc[0][field]
            result=app.create(frame,'2009_10')
            self.assertTrue(all(c['selected'] for c in result['children'][:12]))
            self.assertFalse(any(c['selected'] for c in result['children'][12:]))

    def test_existing_cohort_and_notes_survive_metadata_migration(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/'legacy.db'
            with sqlite3.connect(db) as connection:
                connection.executescript('CREATE TABLE cohorts(id TEXT PRIMARY KEY,created TEXT,basis TEXT,demo INTEGER,frame TEXT); CREATE TABLE reviews(cohort TEXT,child TEXT,status TEXT,note TEXT,updated TEXT,PRIMARY KEY(cohort,child));')
                connection.execute('INSERT INTO cohorts VALUES(?,?,?,?,?)',('old','2026-11-01','2009_10',1,self.frame.to_json(orient='split')))
                connection.execute('INSERT INTO reviews VALUES(?,?,?,?,?)',('old','existing-child','Reviewed','Retain this note','2026-11-01'))
            connection.close()
            app=Dashboard(database=db)
            self.assertEqual(len(app.cohort('old')['children']),60)
            self.assertEqual(app.cohort('old')['provenance'],{})
            with app.connect() as connection:
                self.assertEqual(connection.execute('SELECT note FROM reviews').fetchone()[0],'Retain this note')
