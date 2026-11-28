import unittest
import tempfile
import json
from unittest.mock import patch
from pathlib import Path
from src.uwezo_demo import load_demo,compatibility,demo_available
from src.data_intake import prepare_upload,inspect_source,harmonize
from src.dashboard import Dashboard, synthetic_demo

class UwezoDemoTests(unittest.TestCase):
    def setUp(self):
        directory=tempfile.TemporaryDirectory();self.addCleanup(directory.cleanup)
        self.demo_dir=Path(directory.name)
        frame=synthetic_demo()[['FPrimary','hhmid','age','sex']].rename(columns={'FPrimary':'household_id','hhmid':'child_id','age':'student_age','sex':'gender'})
        frame.to_csv(self.demo_dir/'Uwezo_TZ2017_demo.csv',index=False)
        (self.demo_dir/'profile.json').write_text(json.dumps({'dataset':'Fictional compatibility fixture'}),encoding='utf-8')
        patcher=patch('src.uwezo_demo.DEMO_DIR',self.demo_dir);patcher.start();self.addCleanup(patcher.stop)

    def test_external_demo_requires_explicit_enablement(self):
        with patch.dict('os.environ',{'ELIMU_ENABLE_EXTERNAL_DEMO':'0'}):self.assertFalse(demo_available())
        with patch.dict('os.environ',{'ELIMU_ENABLE_EXTERNAL_DEMO':'1'}):self.assertTrue(demo_available())

    def test_fictional_fixture_has_only_verified_inputs_and_no_predictions(self):
        result=load_demo()
        self.assertEqual(result['report']['rows'],60)
        self.assertEqual(result['report']['basic_inputs_checked'],2)
        self.assertFalse(result['report']['scoring_allowed'])
        self.assertFalse(result['report']['probabilities_generated'])
        self.assertFalse(result['report']['records_saved'])
        self.assertEqual(result['report']['issues'],[])

    def test_age_sex_only_blocked_for_both_scoring_paths(self):
        text=(self.demo_dir/'Uwezo_TZ2017_demo.csv').read_text(encoding='utf-8')
        mapping=inspect_source(text)['suggestions']
        frame,_=harmonize(text,mapping)
        with tempfile.TemporaryDirectory() as d:
            dashboard=Dashboard(database=Path(d)/'reviews.db')
            with self.assertRaisesRegex(ValueError,'Only age and sex'):
                prepare_upload(dict(csv=text,mapping=mapping,basis='2009_10'),dashboard.artifact)
            with self.assertRaisesRegex(ValueError,'Age and sex alone'):
                dashboard.create(frame,'2009_10')
            with dashboard.connect() as connection:
                self.assertEqual(connection.execute('SELECT COUNT(*) FROM cohorts').fetchone()[0],0)
                connection.execute('INSERT INTO cohorts(id,created,basis,demo,frame,metadata) VALUES(?,?,?,?,?,?)',('legacy','2026-11-27','2009_10',0,frame.to_json(orient='split'),'{}'))
            historical=dashboard.cohort('legacy')
            self.assertTrue(historical['assessment_withheld'])
            self.assertEqual(historical['children'],[])

    def test_bad_demo_values_are_reported_without_scoring(self):
        report=compatibility('household_id,child_id,student_age,gender\nA,1,22,unknown\n')
        self.assertTrue(report['issues'])
        self.assertFalse(report['scoring_allowed'])
