import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import HTTPError

import numpy as np
from http.server import ThreadingHTTPServer
from src.dashboard import Dashboard, Handler, synthetic_demo, validate_csv,export_review_csv
from src.phase3_readiness import make_pipeline
from src.model_calibration import fit_calibrators

urlopen=build_opener(ProxyHandler({})).open


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f=synthetic_demo(); y=np.arange(len(f))%2
        pipe=make_pipeline('compact_no_region').fit(f,y)
        cls.artifact={'pipeline':pipe,'calibrator':fit_calibrators(y,pipe.predict_proba(f)[:,1])['sigmoid']}

    def test_upload_keeps_identity_strings_and_rejects_invalid_data(self):
        f=synthetic_demo();f.loc[0,'FPrimary']='0007'
        parsed=validate_csv(f.to_csv(index=False));self.assertEqual(parsed.iloc[0].FPrimary,'0007')
        self.assertTrue(parsed.teacher_absent_days.isna().any())
        for changed in [f.assign(dropout=0),f.assign(age=30),f.assign(sex=1.5),f.assign(missed_hours=np.inf)]:
            with self.assertRaises(ValueError):validate_csv(changed.to_csv(index=False))
        with self.assertRaises(ValueError):validate_csv(f.to_csv(index=False)+f.iloc[:1].to_csv(index=False,header=False))

    def test_reviews_persist_and_remain_isolated(self):
        with tempfile.TemporaryDirectory() as d:
            app=Dashboard(d,self.artifact)
            first=app.create(synthetic_demo(),'2009_10',True)
            second=app.create(synthetic_demo(),'2009_10',True)
            self.assertEqual(sum(c['selected'] for c in first['children']),12)
            child=first['children'][0]
            self.assertEqual(len(child['reasons']),14)
            app.save_review(first['id'],child['id'],'Follow-up needed','Discuss attendance')
            reloaded=Dashboard(d,self.artifact).cohort(first['id'])
            self.assertEqual(reloaded['children'][0]['review']['note'],'Discuss attendance')
            self.assertEqual(app.cohort(second['id'])['children'][0]['review']['status'],'Not reviewed')
            with self.assertRaises(ValueError):app.save_review(first['id'],'bad','Reviewed','')

    def test_http_upload_review_and_token_guard(self):
        with tempfile.TemporaryDirectory() as d:
            app=Dashboard(d,self.artifact)
            server=ThreadingHTTPServer(('127.0.0.1',0),Handler);server.dashboard=app
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            base=f'http://127.0.0.1:{server.server_port}'
            def post(path,data,token=True):
                req=Request(base+path,data=json.dumps(data).encode(),headers={'Content-Type':'application/json',**({'X-Review-Token':app.token} if token else {})})
                with urlopen(req) as r:return json.load(r)
            try:
                with self.assertRaises(HTTPError) as e:post('/api/demo',{},False)
                self.assertEqual(e.exception.code,403)
                cohort=post('/api/score',{'csv':synthetic_demo().to_csv(index=False),'basis':'2009_10'})
                child=cohort['children'][0]['id']
                self.assertTrue(post('/api/review',dict(cohort=cohort['id'],child=child,status='Reviewed',note='Saved'))['saved'])
                with urlopen(base+'/api/cohort/'+cohort['id']) as r:
                    self.assertEqual(json.load(r)['children'][0]['review']['note'],'Saved')
                with urlopen(base+'/export.csv?cohort='+cohort['id']+'&priority=priority') as r:
                    self.assertIn('attachment',r.headers['Content-Disposition'])
                    self.assertEqual(len(r.read().decode().splitlines()),13)
                with urlopen(base+'/demo.csv') as r:
                    self.assertEqual(len(validate_csv(r.read().decode())),60)
                self.assertTrue(post('/api/delete',{'cohort':cohort['id']})['deleted'])
            finally:server.shutdown();server.server_close();thread.join()

    def test_export_filters_and_escapes_spreadsheet_formulas(self):
        cohort={'children':[dict(rank=1,label='=SUM(1,2)',selected=True,probability=.2,missing=0,review=dict(status='Reviewed',note='@formula'))]}
        text=export_review_csv(cohort,'priority','Reviewed')
        self.assertIn("'=SUM",text);self.assertIn("'@formula",text)
        self.assertEqual(len(export_review_csv(cohort,'other').splitlines()),1)
