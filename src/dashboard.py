"""Local educator review dashboard. Run: python -m src.dashboard."""
from .intake_limits import MAX_REQUEST_BYTES
import argparse
from contextlib import contextmanager
import csv
import hashlib
import io
import json
import sqlite3
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit,parse_qs
import threading
import uuid

import joblib
import numpy as np
import pandas as pd
from .phase3_readiness import CORE
from .selected_model import predict_selected

ROOT = Path(__file__).resolve().parents[1]
FIELDS = {
 'age': ('Age',8,13), 'sex': ('Sex code',1,2),
 'urbrur': ('Residence code',1,2), 'over_age': ('Years over-age for grade',-3,7),
 'attend_hours': ('Hours attended last week',0,50), 'missed_hours': ('Hours missed last week',0,50),
 'teacher_absent_days': ('Teacher absent days per month',0,22),
 'travel_minutes': ('School round-trip minutes',0,300), 'school_spend': ('Annual school spending',0,None),
 'asset_count': ('Assets owned (out of 10)',0,10), 'father_edu': ("Father’s education",0,4),
 'mother_edu': ("Mother’s education",0,4), 'hh_size': ('Household size',1,None),
 'electricity': ('Electricity code',0,1)}
INTEGER_FIELDS={'age','sex','urbrur','over_age','teacher_absent_days','asset_count','father_edu','mother_edu','hh_size','electricity'}


def export_review_csv(cohort, priority='all', status='all', search=''):
    if priority not in ('all','priority','other') or status not in ('all','Not reviewed','Reviewed','Follow-up needed','Support arranged'):
        raise ValueError('Invalid export filter.')
    stream=io.StringIO(newline='');writer=csv.writer(stream)
    writer.writerow(['rank','child_id','priority_review','model_probability','missing_answers','review_status','notes'])
    def safe(value):
        text=str(value)
        return "'"+text if text.startswith(('=','+','-','@','\t','\r')) else text
    for child in cohort['children']:
        if priority=='priority' and not child['selected']:continue
        if priority=='other' and child['selected']:continue
        if status!='all' and child['review']['status']!=status:continue
        if search.lower() not in child['label'].lower():continue
        writer.writerow([safe(v) for v in [child['rank'],child['label'],child['selected'],child['probability'],child['missing'],child['review']['status'],child['review']['note']]])
    return stream.getvalue()


def validate_csv(text):
    from .data_intake import read_source
    frame = read_source(text)
    required = ['FPrimary','hhmid']+CORE
    if set(frame)-set(required):
        raise ValueError('Remove unsupported columns: '+', '.join(sorted(set(frame)-set(required))))
    if set(required)-set(frame):
        raise ValueError('Missing columns: '+', '.join(sorted(set(required)-set(frame))))
    if not 1 <= len(frame) <= 10000:
        raise ValueError('Upload between 1 and 10,000 children.')
    for c in ['FPrimary','hhmid']:
        if frame[c].isna().any() or frame[c].str.strip().eq('').any():
            raise ValueError('Child identifiers cannot be blank.')
        frame[c]=frame[c].str.strip()
        if frame[c].str.len().gt(100).any():
            raise ValueError('Identifiers must be at most 100 characters.')
    if frame.duplicated(['FPrimary','hhmid']).any():
        raise ValueError('Duplicate child identifiers. Each household/member pair must be unique.')
    for c in CORE:
        original=frame[c]
        numbers=pd.to_numeric(original, errors='coerce')
        if (original.notna() & numbers.isna()).any() or np.isinf(numbers).any():
            raise ValueError(FIELDS[c][0]+': use a finite number or leave blank.')
        label,low,high=FIELDS[c]
        bad=numbers.lt(low) | (numbers.gt(high) if high is not None else False)
        if c in INTEGER_FIELDS:
            bad=bad | (numbers.notna() & numbers.mod(1).ne(0))
        if bad.any():
            rows=', '.join(str(i+2) for i in np.flatnonzero(bad)[:5])
            raise ValueError(f'{label}: invalid value on CSV line(s) {rows}. Valid range: {low} to {high if high is not None else "no fixed upper bound"}.')
        frame[c]=numbers
    if frame.age.isna().any():
        raise ValueError('Age is required to verify eligibility (8–13).')
    return frame[required]


def synthetic_demo():
    rng=np.random.default_rng(41)
    rows=[]
    for i in range(60):
        rows.append(dict(FPrimary=f'DEMO-{i+1:03}',hhmid='1',age=int(rng.integers(8,14)),
          sex=int(rng.integers(1,3)),urbrur=int(rng.integers(1,3)),over_age=int(rng.integers(-1,5)),
          attend_hours=int(rng.integers(15,41)),missed_hours=int(rng.integers(0,15)),
          teacher_absent_days=np.nan if i%5==0 else int(rng.integers(0,8)),
          travel_minutes=int(rng.integers(5,91)),school_spend=int(rng.integers(20,600)),
          asset_count=int(rng.integers(0,11)),father_edu=int(rng.integers(0,5)),
          mother_edu=int(rng.integers(0,5)),hh_size=int(rng.integers(2,12)),electricity=int(rng.integers(0,2))))
    return pd.DataFrame(rows)


class Dashboard:
    def __init__(self, root=ROOT, artifact=None, database=None):
        self.root=Path(root)
        self.artifact=artifact if artifact is not None else joblib.load(self.root/'data/processed/selected_model.joblib')
        self.db=Path(database) if database else self.root/'data/processed/dashboard.sqlite3'
        self.lock=threading.Lock()
        self.token=uuid.uuid4().hex
        self.storage_label='Hosted shared workspace' if database else 'Local workspace'
        self.db.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as c:
            c.executescript('CREATE TABLE IF NOT EXISTS cohorts(id TEXT PRIMARY KEY, created TEXT, basis TEXT, demo INTEGER, frame TEXT); CREATE TABLE IF NOT EXISTS reviews(cohort TEXT, child TEXT, status TEXT, note TEXT, updated TEXT, PRIMARY KEY(cohort,child));')

            if 'metadata' not in {r[1] for r in c.execute('PRAGMA table_info(cohorts)')}:
                c.execute("ALTER TABLE cohorts ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}'")

    @contextmanager
    def connect(self):
        connection=sqlite3.connect(self.db)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def prepare_upload(self, data):
        from .data_intake import prepare_upload
        return prepare_upload(data, self.artifact)

    def create(self, frame, basis, demo=False, metadata=None):
        if frame[[c for c in CORE if c not in ('age','sex')]].notna().sum(axis=1).eq(0).any():
            raise ValueError('Age and sex alone are insufficient for this app assessment. Use the compatibility demonstration instead.')
        # Score before persisting so invalid requests never create a cohort.
        predict_selected(self.artifact,frame,money_basis=basis)
        key=uuid.uuid4().hex
        with self.connect() as c:
            c.execute('INSERT INTO cohorts(id,created,basis,demo,frame,metadata) VALUES(?,?,?,?,?,?)',(key,datetime.now(timezone.utc).isoformat(),basis,int(demo),frame.to_json(orient='split'),json.dumps(metadata or {})))
        return self.cohort(key)

    def cohort(self, key):
        with self.connect() as c:
            row=c.execute('SELECT created,basis,demo,frame,metadata FROM cohorts WHERE id=?',(key,)).fetchone()
            reviews={r[0]:dict(status=r[1],note=r[2],updated=r[3]) for r in c.execute('SELECT child,status,note,updated FROM reviews WHERE cohort=?',(key,))}
        if not row:
            raise ValueError('Cohort not found.')
        frame=pd.read_json(io.StringIO(row[3]),orient='split',dtype={'FPrimary':str,'hhmid':str})
        if frame[[c for c in CORE if c not in ('age','sex')]].notna().sum(axis=1).eq(0).any():
            from .data_intake import quality_report
            quality=quality_report(frame,self.artifact,row[1],json.loads(row[4]))
            return dict(id=key,created=row[0],basis=row[1],demo=bool(row[2]),children=[],assessment_withheld=True,
                        quality=quality,provenance=json.loads(row[4]),missing_cells=quality['missing_cells'],missing_children=quality['missing_children'])
        scores=predict_selected(self.artifact,frame,money_basis=row[1])
        pipe=self.artifact['pipeline']
        aligned=frame.copy()
        if row[1]=='2013_14':
            aligned['school_spend']=aligned.school_spend/(174/107.5)
        transformed=pipe[:-1].transform(aligned)
        slope=float(self.artifact['calibrator'].coef_[0,0])
        contributions=transformed*pipe.named_steps['model'].coef_[0]*slope
        from .data_intake import quality_report
        used=pipe.named_steps['fill'].transform(pipe.named_steps['context'].transform(aligned))
        children=[]
        for i,r in scores.iterrows():
            child=hashlib.sha256(json.dumps([str(r.FPrimary),str(r.hhmid)]).encode()).hexdigest()[:24]
            values={c:None if pd.isna(frame.iloc[i][c]) else float(frame.iloc[i][c]) for c in CORE}
            reasons=[dict(feature=c,label=FIELDS[c][0],value=values[c],used_value=float(used[i,j]),contribution=float(contributions[i,j]),imputed=values[c] is None) for j,c in enumerate(CORE)]
            children.append(dict(id=child,_tie_key=f'{r.FPrimary}:{r.hhmid}',label=f'{r.FPrimary} / {r.hhmid}',probability=float(r.probability),selected=bool(r.selected),values=values,
              processed={c:float(used[i,j]) for j,c in enumerate(CORE)},missing=sum(v is None for v in values.values()),reasons=sorted(reasons,key=lambda x:abs(x['contribution']),reverse=True),
              review=reviews.get(child,dict(status='Not reviewed',note='',updated=None))))
        children.sort(key=lambda x:(-x['probability'],hashlib.sha256(x['_tie_key'].encode()).hexdigest(),x['_tie_key']))
        for i,c in enumerate(children):
            c['rank']=i+1
            del c['_tie_key']
        return dict(id=key,created=row[0],basis=row[1],demo=bool(row[2]),children=children,quality=quality_report(frame,self.artifact,row[1],json.loads(row[4])),provenance=json.loads(row[4]),
                    missing_cells=int(frame[CORE].isna().sum().sum()),missing_children=int(frame[CORE].isna().any(axis=1).sum()))

    def save_review(self,key,child,status,note):
        if status not in ('Not reviewed','Reviewed','Follow-up needed','Support arranged'):
            raise ValueError('Invalid review status.')
        if not isinstance(note,str) or len(note)>4000:
            raise ValueError('Notes must be at most 4,000 characters.')
        if child not in {c['id'] for c in self.cohort(key)['children']}:
            raise ValueError('Child not found in this cohort.')
        with self.connect() as c:
            c.execute('INSERT OR REPLACE INTO reviews VALUES(?,?,?,?,?)',(key,child,status,note,datetime.now(timezone.utc).isoformat()))


class Handler(BaseHTTPRequestHandler):
    def log_message(self,format,*args):
        pass  # Do not log child identifiers or request bodies.

    def send(self,data,status=200,kind='application/json',download=None):
        body=data.encode() if isinstance(data,str) else json.dumps(data,allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        if download:self.send_header('Content-Disposition',f'attachment; filename="{download}"')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'")
        self.end_headers();self.wfile.write(body)

    def do_GET(self):
        try:
            parsed=urlsplit(self.path)
            if parsed.path=='/api/uwezo-demo':
                from .uwezo_demo import load_demo, demo_available
                if not demo_available():return self.send(dict(error='Optional external demonstration is disabled.'),404)
                return self.send(load_demo())
            if parsed.path=='/uwezo-demo.csv':
                from .uwezo_demo import DEMO_DIR, demo_available
                if not demo_available():return self.send(dict(error='Optional external demonstration is disabled.'),404)
                return self.send((DEMO_DIR/'Uwezo_TZ2017_demo.csv').read_text(encoding='utf-8'),kind='text/csv',download='Uwezo_TZ2017_demo.csv')
            if parsed.path=='/processing.json':
                key=parse_qs(parsed.query).get('cohort',[''])[0]
                cohort=self.server.dashboard.cohort(key)
                return self.send(dict(created=cohort['created'],quality=cohort['quality'],provenance=cohort['provenance']),download='ElimuSentry_Processing_Record.json')
            if parsed.path=='/export.csv':
                args=parse_qs(parsed.query)
                key=args.get('cohort',[''])[0]
                cohort=self.server.dashboard.cohort(key)
                content=export_review_csv(cohort,args.get('priority',['all'])[0],args.get('status',['all'])[0],args.get('search',[''])[0])
                return self.send(content,kind='text/csv',download='ElimuSentry_Review_List.csv')
            if self.path=='/api/config':
                from .uwezo_demo import demo_available
                return self.send(dict(external_demo_available=demo_available(),token=self.server.dashboard.token,workspace=self.server.dashboard.storage_label,fields={k:dict(label=v[0],min=v[1],max=v[2]) for k,v in FIELDS.items()}))
            if self.path=='/api/cohorts':
                with self.server.dashboard.connect() as c:
                    rows=c.execute('SELECT id,created,basis,demo FROM cohorts ORDER BY created DESC').fetchall()
                return self.send([dict(id=r[0],created=r[1],basis=r[2],demo=bool(r[3])) for r in rows])
            if self.path.startswith('/api/cohort/'):
                return self.send(self.server.dashboard.cohort(self.path.split('/')[-1]))
            if self.path=='/api/evidence':
                p=ROOT/'phase2_implementation'
                return self.send(dict(metrics=pd.read_csv(p/'selected_model_metrics.csv').fillna('').to_dict('records'),comparison=pd.read_csv(p/'temporal_precision_recall_f1.csv').to_dict('records')))
            if self.path=='/template.csv':
                return self.send(','.join(['FPrimary','hhmid']+CORE)+'\n',kind='text/csv',download='ElimuSentry_Input_Template.csv')
            if self.path=='/demo.csv':
                return self.send(synthetic_demo().to_csv(index=False),kind='text/csv',download='ElimuSentry_Synthetic_Demo.csv')
            files={'/':'index.html','/app.js':'app.js','/style.css':'style.css'}
            if self.path in files:
                name=files[self.path];kind={'html':'text/html','js':'text/javascript','css':'text/css'}[name.split('.')[-1]]
                return self.send((ROOT/'ui'/name).read_text(encoding='utf-8'),kind=kind)
            self.send(dict(error='Not found'),404)
        except ValueError as e:self.send(dict(error=str(e)),400)
        except Exception:self.send(dict(error='The request could not be completed.'),500)

    def do_POST(self):
        try:
            if self.headers.get('X-Review-Token') != self.server.dashboard.token:
                return self.send(dict(error='Reload this page to reconnect.'),403)
            length=int(self.headers.get('Content-Length','0'))
            if not 0 < length <= MAX_REQUEST_BYTES:
                return self.send(dict(error='Request exceeds the server limit. Choose a file up to 25 MB.'),413)
            if urlsplit(self.path).path=='/api/archive':
                from .archive_intake import inspect_archive
                member=parse_qs(urlsplit(self.path).query).get('member',[None])[0]
                table=parse_qs(urlsplit(self.path).query).get('table',[None])[0]
                return self.send(inspect_archive(self.rfile.read(length),member,table))
            if urlsplit(self.path).path=='/api/document':
                from .document_intake import inspect_document
                query=parse_qs(urlsplit(self.path).query)
                return self.send(inspect_document(self.rfile.read(length),query.get('filename',[''])[0],query.get('table',[None])[0]))
            data=json.loads(self.rfile.read(length))
            app=self.server.dashboard
            if self.path=='/api/compatibility':
                from .uwezo_demo import compatibility
                return self.send(compatibility(data['csv']))
            if self.path=='/api/inspect':
                from .data_intake import inspect_source
                return self.send(inspect_source(data['csv']))
            if self.path=='/api/preview':
                return self.send(app.prepare_upload(data)[2])
            if self.path=='/api/score' and 'mapping' in data:
                frame,audit,preview=app.prepare_upload(data)
                if data.get('confirmed') is not True or data.get('digest')!=preview['digest']:
                    raise ValueError('Review and confirm the current data checks before scoring.')
                return self.send(app.create(frame,data['basis'],metadata=audit))
            if self.path=='/api/score':
                return self.send(app.create(validate_csv(data['csv']),data['basis']))
            if self.path=='/api/demo':
                return self.send(app.create(synthetic_demo(),'2009_10',True))
            if self.path=='/api/review':
                app.save_review(data['cohort'],data['child'],data['status'],data['note'])
                return self.send(dict(saved=True))
            if self.path=='/api/delete':
                with app.connect() as c:
                    c.execute('DELETE FROM reviews WHERE cohort=?',(data['cohort'],))
                    c.execute('DELETE FROM cohorts WHERE id=?',(data['cohort'],))
                return self.send(dict(deleted=True))
            self.send(dict(error='Not found'),404)
        except (ValueError,KeyError,pd.errors.ParserError) as e:self.send(dict(error=str(e)),400)
        except Exception:self.send(dict(error='Unable to complete the request. Check the input and try again.'),500)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8765);args=parser.parse_args()
    try:app=Dashboard()
    except FileNotFoundError:raise SystemExit('Train the local model first: python -m src.phase3_readiness')
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler);server.dashboard=app
    print(f'ElimuSentry: http://127.0.0.1:{args.port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
