import test from 'node:test'
import assert from 'node:assert/strict'
import {redactRecord, shareCandidates, studioParameterRows, summary, validateRecord} from '../plugin/core/records.js'

function fixture(parameters) {
  const enter = {seq:1, kind:'enter', moduleId:1, callId:1, inputs:[]}
  if (parameters !== undefined) enter.parameters = parameters
  return {schemaVersion:1, projectId:'p', runId:'r', status:'completed', modules:[{id:1,path:'',type:'Layer'}],
    events:[enter,{seq:2,kind:'exit',moduleId:1,callId:1,outputs:[]}], warnings:[], edges:[],
    graph:{status:'skipped',nodes:[],edges:[]}}
}

test('only synthetic workbench records retain approved scalar arguments', () => {
  const rows = [{name:'H',index:1,value:37},{name:'image_width',index:3,value:49},
    {name:'is_causal',index:4,value:false},{name:'mask',index:5,value:null}]
  const record = fixture(rows.map(row => ({...row,extra:'private'})))
  const clean = validateRecord(redactRecord(record,{synthetic:true}))
  assert.deepEqual(clean.events[0].parameters, rows)
  assert.ok(!JSON.stringify(clean).includes('private'))
  assert.deepEqual(redactRecord({...record,synthetic:true}),redactRecord(fixture()))
  assert.deepEqual(redactRecord(fixture(),{synthetic:true}),redactRecord(fixture()))
  assert.equal(summary(record,1),summary(fixture(),1))
  assert.deepEqual(shareCandidates(record),[])
  assert.deepEqual(studioParameterRows(undefined),[])
})

test('invalid scalar data cannot escape through parameters or offline diagrams', () => {
  const row = {name:'patch_size',index:0,value:4}
  const invalid = [null, {}, [null], [row,row], [row,{...row,index:2}], [row,{...row,name:'stride'}],
    ...['secret','user_id','data','offset','mask','training','use_secret','token_id'].map(name => [{...row,name}]),
    ...[null,false,'4',{},[4],4.1,Infinity,NaN,2**53].map(value => [{...row,value}]),
    ...[-1,128,1.2].map(index => [{...row,index}]), Array(33).fill(row)]
  for (const rows of invalid) {
    assert.throws(() => validateRecord(fixture(rows)), /调用参数/)
    assert.deepEqual(studioParameterRows(rows),[])
  }
  const record = fixture()
  record.events[1].parameters = [row]
  assert.throws(() => validateRecord(record), /调用参数/)
})
