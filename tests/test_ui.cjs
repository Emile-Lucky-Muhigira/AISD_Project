const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const area = {innerHTML:''};
const requests=[];
class FakeXHR {
 constructor(){this.upload={};requests.push(this);}
 open(method,path){this.method=method;this.path=path;}
 setRequestHeader(){}
 send(body){this.body=body;}
 abort(){this.onabort?.();}
 complete(status,body){this.status=status;this.responseText=JSON.stringify(body);this.onload();}
}
const context=vm.createContext({document:{querySelector:s=>s==='#intake-transfer'?area:null},XMLHttpRequest:FakeXHR,URLSearchParams,TextEncoder,console,setTimeout,location:{hash:'#upload'}});
const code=fs.readFileSync('ui/app.js','utf8');
vm.runInContext(code.slice(0,code.indexOf("window.addEventListener('hashchange'")),context);
const run=s=>vm.runInContext(s,context);
(async()=>{
 run("config={token:'fictional-test-token'}; intakeSerial=1;");
 let p=run("transferRequest('/api/inspect','{}','application/json',1)");let x=requests.at(-1);
 assert.equal(x.method,'POST');assert.equal(x.path,'/api/inspect');
 x.upload.onprogress({loaded:5,total:10,lengthComputable:true});assert.match(area.innerHTML,/50%/);
 x.upload.onload();assert.equal(run('transfer.stage'),'Checking file');assert.doesNotMatch(area.innerHTML,/value="100"/);
 x.complete(200,{rows:2});assert.equal((await p).rows,2);
 p=run("transferRequest('/api/inspect','{}','application/json',1)");x=requests.at(-1);x.complete(400,{error:'Invalid age'});await assert.rejects(p,/Invalid age/);
 p=run("transferRequest('/api/inspect','{}','application/json',1)");x=requests.at(-1);x.ontimeout();await assert.rejects(p,/timed out/);
 p=run("transferRequest('/api/inspect','{}','application/json',1)");x=requests.at(-1);x.onerror();await assert.rejects(p,/interrupted/);
 const old=run("transferRequest('/api/inspect','{}','application/json',1)");const oldRejected=assert.rejects(old,/cancelled/);
 run("intakeSerial=2;");p=run("transferRequest('/api/document',new Uint8Array([1]),'application/octet-stream',2)");await oldRejected;
 x=requests.at(-1);x.upload.onprogress({loaded:1,total:4,lengthComputable:true});run("setTransfer(1,'Obsolete',99,'Stale request')");assert.equal(run('transfer.percent'),25);x.complete(200,{tables:[]});await p;
 run("evidence={metrics:[{cohort:'primary_temporal',n:731,events:76,selected_n:146,tp:30,fp:116,fn:46,tn:539,precision_at_capacity:30/146,recall_at_capacity:30/76,f1:60/222,average_precision:.214}],comparison:[]};");
 const results=run('results()');assert.match(results,/Historical evidence only/);assert.match(results,/146 children flagged by the model/);assert.match(results,/76 children actually dropped out/);assert.match(results,/30 were flagged · 46 were missed/);assert.match(results,/30 later dropped out · 116 did not drop out/);
 run("cohort={id:'fictional',demo:false,children:[{selected:true,review:{status:'Not reviewed'}}],missing_cells:0,missing_children:0,basis:'2009_10'};");
 const overview=run('overview()');assert.match(overview,/not a dropout diagnosis/);assert.match(overview,/predicted priority, not confirmed dropouts/);
 console.log('Passed: upload progress, server-check stage, validation error, timeout, network error, cancellation, stale updates, historical group counts and cohort labels.');
})().catch(error=>{console.error(error);process.exitCode=1;});
