import ast,json,tempfile,unittest,hashlib
from pathlib import Path
from prototype.zpcm_memory import ZPCMError,ZPCMMemory,canonical
from prototype.shared_evidence_protocol import SQLiteEvidenceStore
class Tests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name)/"m.db";self.m=ZPCMMemory(self.path)
 def tearDown(self):self.m.close();self.tmp.cleanup()
 def test_domain_event_queries_have_composite_index(self):
  index_names={row[1] for row in self.m.db.execute("PRAGMA index_list(memory_events)")}
  self.assertIn("memory_events_type_scope_seq",index_names)
  plans={
   "forward": self.m.db.execute("EXPLAIN QUERY PLAN SELECT seq FROM memory_events WHERE event_type=? AND scope=? AND seq>? AND seq<=? ORDER BY seq LIMIT ?",("m2_cognition","s",0,100,10)).fetchall(),
   "reverse": self.m.db.execute("EXPLAIN QUERY PLAN SELECT seq FROM memory_events WHERE event_type=? AND scope=? AND seq<? AND seq<=? ORDER BY seq DESC LIMIT ?",("m2_cognition","s",100,100,10)).fetchall(),
   "latest": self.m.db.execute("EXPLAIN QUERY PLAN SELECT COALESCE(MAX(seq),0) FROM memory_events WHERE event_type=? AND scope=?",("m2_cognition","s")).fetchall(),
  }
  for query_name, rows in plans.items():
   detail=" ".join(str(row[3]) for row in rows)
   with self.subTest(query=query_name):
    self.assertIn("memory_events_type_scope_seq",detail)

 def test_public_domain_event_methods_have_one_canonical_definition(self):
  source=Path(__file__).resolve().parents[1]/"prototype"/"zpcm_memory.py"
  tree=ast.parse(source.read_text(encoding="utf-8"))
  memory=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=="ZPCMMemory")
  targets={"append_domain_event","iter_domain_events","get_domain_event","iter_domain_events_reverse"}
  counts={name:0 for name in targets}
  for node in memory.body:
   if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in targets:
    counts[node.name]+=1
  self.assertEqual(counts,{name:1 for name in targets})

 def test_authorization_index_rebuild_streams_scoped_events(self):
  self.m.append_lifecycle_event(
   event_id="e12a6:candidate:rel:streamed@1",scope="project",
   payload={"schema_version":"e12a6-lifecycle-event-v1","kind":"candidate_registered",
    "body":{"candidate":{"candidate_id":"rel:streamed","version":1,"evidence_ids":[]}}},
   expected_sequence=0)
  original=self.m.iter_domain_events
  calls=[]
  def tracked(**kwargs):
   calls.append(kwargs)
   return original(**kwargs)
  self.m.iter_domain_events=tracked
  # Normal reopen/reconciliation skips history already covered by the checkpoint.
  self.m._rebuild_authorization_consumption_index()
  self.assertEqual(calls,[])
  # Explicit repair still performs a bounded full replay from sequence zero.
  self.m._rebuild_authorization_consumption_index(force=True)
  self.assertEqual(calls,[{"event_type":"e12a6_lifecycle","scope":"project","after_sequence":0}])


 def test_authorization_checkpoint_advances_with_each_lifecycle_append(self):
  receipt=self.m.append_lifecycle_event(
   event_id="e12a6:candidate:rel:checkpoint@1",scope="project",
   payload={"schema_version":"e12a6-lifecycle-event-v1","kind":"candidate_registered",
    "body":{"candidate":{"candidate_id":"rel:checkpoint","version":1,"evidence_ids":[]}}},
   expected_sequence=0)
  row=self.m.db.execute(
   "SELECT checkpoint_sequence FROM e12a6_authorization_consumption_checkpoints WHERE scope=?",
   ("project",)).fetchone()
  self.assertEqual(row["checkpoint_sequence"],receipt["sequence"])

 def test_authorization_checkpoint_ahead_of_history_fails_closed(self):
  receipt=self.m.append_lifecycle_event(
   event_id="e12a6:candidate:rel:checkpoint-ahead@1",scope="project",
   payload={"schema_version":"e12a6-lifecycle-event-v1","kind":"candidate_registered",
    "body":{"candidate":{"candidate_id":"rel:checkpoint-ahead","version":1,"evidence_ids":[]}}},
   expected_sequence=0)
  self.m.db.execute(
   "UPDATE e12a6_authorization_consumption_checkpoints SET checkpoint_sequence=? WHERE scope=?",
   (receipt["sequence"]+1,"project"))
  with self.assertRaisesRegex(ZPCMError,"checkpoint is invalid or ahead"):
   self.m._rebuild_authorization_consumption_index()


 def test_generic_domain_events_share_the_authoritative_event_log(self):
  first=self.m.append_domain_event(event_type="m2_cognition",event_id="m2:obs:1",
      scope="project",payload={"kind":"observation","record_id":"obs-1"},expected_sequence=0)
  second=self.m.append_domain_event(event_type="m2_cognition",event_id="m2:obs:2",
      scope="project",payload={"kind":"observation","record_id":"obs-2"},expected_sequence=first["sequence"])
  self.assertFalse(first["replayed"]);self.assertFalse(second["replayed"])
  events=self.m.replay_domain_events(event_type="m2_cognition",scope="project")
  self.assertEqual([x["event_id"] for x in events],["m2:obs:1","m2:obs:2"])
  self.assertEqual(self.m.db.execute("SELECT COUNT(*) FROM memory_events").fetchone()[0],2)
 def test_domain_event_retry_is_idempotent_and_content_conflicts_fail(self):
  first=self.m.append_domain_event(event_type="m2_cognition",event_id="m2:obs:1",
      scope="project",payload={"kind":"observation","record_id":"obs-1"},expected_sequence=0)
  replay=self.m.append_domain_event(event_type="m2_cognition",event_id="m2:obs:1",
      scope="project",payload={"kind":"observation","record_id":"obs-1"},expected_sequence=0)
  self.assertTrue(replay["replayed"]);self.assertEqual(first["sequence"],replay["sequence"])
  with self.assertRaises(ZPCMError):
   self.m.append_domain_event(event_type="m2_cognition",event_id="m2:obs:1",
       scope="project",payload={"kind":"observation","record_id":"changed"},expected_sequence=0)
 def test_domain_event_batch_append_is_atomic_ordered_and_idempotent(self):
  batch=[
   {"event_id":"m2:batch:1","payload":{"kind":"candidate","n":1}},
   {"event_id":"m2:batch:2","payload":{"kind":"candidate","n":2}},
  ]
  receipts=self.m.append_domain_events(
   event_type="m2_cognition",scope="project",events=batch,expected_sequence=0)
  self.assertEqual([item["sequence"] for item in receipts],[1,2])
  self.assertTrue(all(not item["replayed"] for item in receipts))
  replay=self.m.append_domain_events(
   event_type="m2_cognition",scope="project",events=batch,expected_sequence=0)
  self.assertEqual([item["sequence"] for item in replay],[1,2])
  self.assertTrue(all(item["replayed"] for item in replay))
  self.assertEqual([
   event["event_id"] for event in self.m.iter_domain_events(
    event_type="m2_cognition",scope="project")
  ],["m2:batch:1","m2:batch:2"])

 def test_domain_event_batch_append_rejects_partial_replay_and_stale_sequence(self):
  self.m.append_domain_event(
   event_type="m2_cognition",event_id="m2:existing",scope="project",
   payload={"kind":"candidate","n":1},expected_sequence=0)
  with self.assertRaisesRegex(ZPCMError,"partial domain batch replay conflict"):
   self.m.append_domain_events(
    event_type="m2_cognition",scope="project",events=[
     {"event_id":"m2:existing","payload":{"kind":"candidate","n":1}},
     {"event_id":"m2:new","payload":{"kind":"candidate","n":2}},
    ],expected_sequence=1)
  with self.assertRaisesRegex(ZPCMError,"stale domain sequence"):
   self.m.append_domain_events(
    event_type="m2_cognition",scope="project",events=[
     {"event_id":"m2:stale","payload":{"kind":"candidate","n":3}},
    ],expected_sequence=0)
  self.assertEqual(self.m.db.execute(
   "SELECT COUNT(*) FROM memory_events WHERE event_id IN (?,?)",
   ("m2:new","m2:stale")).fetchone()[0],0)

 def test_domain_event_batch_append_keeps_privileged_events_on_authorized_path(self):
  with self.assertRaisesRegex(ZPCMError,"authorized lifecycle append API"):
   self.m.append_domain_events(
    event_type="e12a6_lifecycle",scope="project",events=[
     {"event_id":"e12a6:batch:blocked","payload":{"kind":"candidate_registered"}},
    ],expected_sequence=0)

 def test_domain_sequences_are_isolated_by_type_and_scope(self):
  self.m.append_domain_event(event_type="m2_cognition",event_id="m2:1",scope="a",payload={"n":1},expected_sequence=0)
  self.m.append_domain_event(event_type="m2_cognition",event_id="m2:2",scope="b",payload={"n":2},expected_sequence=0)
  self.m.append_domain_event(event_type="other_domain",event_id="other:1",scope="a",payload={"n":3},expected_sequence=0)
  self.assertEqual(len(self.m.replay_domain_events(event_type="m2_cognition",scope="a")),1)
  self.assertEqual(len(self.m.replay_domain_events(event_type="m2_cognition",scope="b")),1)
  self.assertEqual(len(self.m.replay_domain_events(event_type="other_domain",scope="a")),1)
 def test_domain_replay_verifies_payload_digest(self):
  self.m.append_domain_event(event_type="m2_cognition",event_id="m2:obs:1",
      scope="project",payload={"kind":"observation"},expected_sequence=0)
  # Simulate offline database corruption, bypassing in-process guards.
  self.m.db.execute("DROP TRIGGER memory_events_reject_update")
  self.m.db.execute("UPDATE memory_events SET payload_json=? WHERE event_id=?",
      ('{"kind":"tampered"}',"m2:obs:1"))
  with self.assertRaises(ZPCMError):
   self.m.replay_domain_events(event_type="m2_cognition",scope="project")

 def test_protocol_projection_idempotent_redacts_non_support(self):
  es=[{"event_id":"e1","event_type":"observation","payload_digest":"d1","payload":{"scope":"s","split":"SUPPORT"}},
      {"event_id":"e2","event_type":"evidence_reveal","payload_digest":"d2","payload":{"scope":"s","split":"LOCKED_TEST","target_or_feedback":"SECRET","learner_track":"srok"}},
      {"event_id":"e3","event_type":"evidence_reveal","payload_digest":"d3","payload":{"scope":"s","split":"SUPPORT","target_or_feedback":"yes","learner_track":"srok"}}]
  self.assertEqual(self.m.sync_protocol_events(es,scope="s",learner_track="srok"),3)
  self.assertEqual(self.m.sync_protocol_events(es,scope="s",learner_track="srok"),0)
  data=str(self.m.retrieve(scope="s",max_items=9));self.assertNotIn("SECRET",data);self.assertNotIn('"target_or_feedback": "yes"',data)
  self.assertTrue(self.m.verify_integrity()["ok"])
 def test_support_targets_are_always_redacted_from_memory_projection(self):
  e={"event_id":"e","event_type":"evidence_reveal","payload_digest":"d","payload":{"scope":"s","split":"SUPPORT","target_or_feedback":"answer","learner_track":"srok"}}
  self.m.sync_protocol_events([e],scope="s",learner_track="srok")
  self.assertNotIn("answer",str(self.m.retrieve(scope="s")))
 def test_assertions_conflict_and_retraction(self):
  self.assertEqual(self.m.add_assertion(assertion_id="a1",subject_id="x",predicate="color",object_value="blue",scope="s",source_event_id="a1e"),"ACTIVE")
  self.assertEqual(self.m.add_assertion(assertion_id="a2",subject_id="x",predicate="color",object_value="red",scope="s",source_event_id="a2e"),"CONTESTED")
  self.assertEqual({x["status"] for x in self.m.assertions(scope="s")},{"CONTESTED"})
  self.m.retract_assertion("a2",event_id="r2",scope="s")
  self.assertEqual([x["status"] for x in self.m.assertions(scope="s")],["ACTIVE","RETRACTED"])
 def test_scope_and_working_set_budgets(self):
  for i in range(5):self.m.append_item(item_id=f"i{i}",item_type="semantic",scope="s",content={"text":f"fact {i}"},source_event_id=f"src{i}")
  self.m.append_item(item_id="other",item_type="semantic",scope="other",content={"text":"secret"},source_event_id="other-src")
  p=self.m.retrieve(scope="s",max_items=2,max_bytes=4096);self.assertEqual(p["item_count"],2);self.assertTrue(p["truncated"]);self.assertFalse(p["complete"]);self.assertNotIn("secret",str(p))
 def test_byte_budget_and_reopen(self):
  self.m.append_item(item_id="large",item_type="episode",scope="s",content={"text":"x"*1000},source_event_id="large-src")
  p=self.m.retrieve(scope="s",max_bytes=64);self.assertEqual(p["item_count"],0);self.assertTrue(p["truncated"])
  self.m.close();self.m=ZPCMMemory(self.path);self.assertEqual(self.m.retrieve(scope="s")["item_count"],1)
 def test_sync_episode_projects_authoritative_e09_event_log(self):
  source=SQLiteEvidenceStore(Path(self.tmp.name)/"e09.db")
  try:
   source.append_event(episode_id="ep",event_id="obs-1",event_type="observation",
       idempotency_key="obs-1",actor_role="runner",
       payload={"observation_id":"o1","scope":"s","split":"SUPPORT"})
   self.assertEqual(self.m.sync_episode(source,episode_id="ep",scope="s",learner_track="srok"),1)
   self.assertEqual(self.m.sync_episode(source,episode_id="ep",scope="s",learner_track="srok"),0)
   packet=self.m.retrieve(scope="s")
   self.assertEqual(packet["item_count"],1)
   self.assertEqual(packet["items"][0]["source_event_id"],"obs-1")
  finally:source.close()

 def test_keyset_reader_pages_typed_scope_without_offset(self):
  first=self.m.append_domain_event(event_type="m2_cognition",event_id="m2:1",
      scope="project",payload={"n":1},expected_sequence=0)
  self.m.append_domain_event(event_type="other",event_id="other:1",
      scope="project",payload={"n":99},expected_sequence=0)
  second=self.m.append_domain_event(event_type="m2_cognition",event_id="m2:2",
      scope="project",payload={"n":2},expected_sequence=first["sequence"])
  third=self.m.append_domain_event(event_type="m2_cognition",event_id="m2:3",
      scope="project",payload={"n":3},expected_sequence=second["sequence"])
  events=list(self.m.iter_domain_events(event_type="m2_cognition",scope="project",page_size=2))
  self.assertEqual([event["event_id"] for event in events],["m2:1","m2:2","m2:3"])
  tail=list(self.m.iter_domain_events(event_type="m2_cognition",scope="project",
                                      after_sequence=first["sequence"],page_size=1))
  self.assertEqual([event["event_id"] for event in tail],["m2:2","m2:3"])
  self.assertEqual([event["sequence"] for event in events],sorted(event["sequence"] for event in events))

 def test_keyset_reader_uses_fixed_high_water_mark(self):
  first=self.m.append_domain_event(event_type="m2_cognition",event_id="m2:1",
      scope="project",payload={"n":1},expected_sequence=0)
  iterator=self.m.iter_domain_events(event_type="m2_cognition",scope="project",page_size=1)
  self.assertEqual(next(iterator)["event_id"],"m2:1")
  self.m.append_domain_event(event_type="m2_cognition",event_id="m2:2",
      scope="project",payload={"n":2},expected_sequence=first["sequence"])
  self.assertEqual(list(iterator),[])

 def test_keyset_reader_fetches_payloads_once_per_bounded_page(self):
  for i in range(3):
   self.m.append_domain_event(event_type="m2_cognition",event_id=f"m2:{i+1}",
       scope="project",payload={"n":i+1},expected_sequence=i)
  statements=[]
  self.m.db.set_trace_callback(statements.append)
  try:
   events=list(self.m.iter_domain_events(event_type="m2_cognition",scope="project",page_size=3))
  finally:
   self.m.db.set_trace_callback(None)
  self.assertEqual([event["payload"] for event in events],[{"n":1},{"n":2},{"n":3}])
  payload_page_reads=[sql for sql in statements if "SELECT seq,event_id,payload_json,payload_digest,recorded_at FROM memory_events" in sql]
  per_event_reads=[sql for sql in statements if "SELECT payload_json FROM memory_events WHERE seq=" in sql]
  self.assertEqual(len(payload_page_reads),1)
  self.assertEqual(per_event_reads,[])


 def test_reverse_keyset_reader_fetches_payloads_once_per_bounded_page(self):
  for i in range(3):
   self.m.append_domain_event(event_type="m2_cognition",event_id=f"reverse:{i+1}",
       scope="project",payload={"n":i+1},expected_sequence=i)
  statements=[]
  self.m.db.set_trace_callback(statements.append)
  try:
   events=list(self.m.iter_domain_events_reverse(
       event_type="m2_cognition",scope="project",page_size=3))
  finally:
   self.m.db.set_trace_callback(None)
  self.assertEqual([event["payload"] for event in events],[{"n":3},{"n":2},{"n":1}])
  payload_page_reads=[sql for sql in statements if "SELECT seq,event_id,payload_json,payload_digest,recorded_at FROM memory_events" in sql]
  per_event_reads=[sql for sql in statements if "SELECT payload_json FROM memory_events WHERE seq=" in sql]
  self.assertEqual(len(payload_page_reads),1)
  self.assertEqual(per_event_reads,[])

 def test_keyset_reader_verifies_each_page_digest(self):
  self.m.append_domain_event(event_type="m2_cognition",event_id="m2:1",
      scope="project",payload={"n":1},expected_sequence=0)
  self.m.append_domain_event(event_type="m2_cognition",event_id="m2:2",
      scope="project",payload={"n":2},expected_sequence=1)
  # Simulate offline database corruption, bypassing in-process guards.
  self.m.db.execute("DROP TRIGGER memory_events_reject_update")
  self.m.db.execute("UPDATE memory_events SET payload_json=? WHERE event_id=?",
      ('{"n":999}',"m2:2"))
  iterator=self.m.iter_domain_events(event_type="m2_cognition",scope="project",page_size=1)
  self.assertEqual(next(iterator)["event_id"],"m2:1")
  with self.assertRaises(ZPCMError):
   next(iterator)

 def test_keyset_reader_rejects_invalid_page_size(self):
  for size in (0,-1,True,1.5,4097):
   with self.subTest(size=size),self.assertRaises(ZPCMError):
    list(self.m.iter_domain_events(event_type="m2_cognition",scope="project",page_size=size))

 def test_generic_domain_api_cannot_bypass_e12a6_authorization_consumption(self):
  payload={"kind":"authorization_consumed","body":{"receipt_id":"receipt-1","nonce":"nonce-1","scope":"s"}}
  with self.assertRaises(ZPCMError):
   self.m.append_domain_event(event_type="e12a6_lifecycle",event_id="e12a6:authorization-consumed:receipt-1",
       scope="s",payload=payload,expected_sequence=0)
  with self.assertRaises(ZPCMError):
   self.m.append_domain_event(event_type="untrusted_domain",event_id="bypass:1",
       scope="s",payload=payload,expected_sequence=0)
  self.assertEqual(self.m.db.execute("SELECT COUNT(*) FROM memory_events").fetchone()[0],0)

 def test_event_payload_hard_limit_rejects_before_append(self):
  m=ZPCMMemory(Path(self.tmp.name)/"limited.db",max_event_payload_bytes=64,max_page_bytes=128)
  try:
   with self.assertRaises(ZPCMError):
    m.append_domain_event(event_type="x",event_id="too-big",scope="s",
        payload={"text":"x"*100},expected_sequence=0)
   self.assertEqual(m.db.execute("SELECT COUNT(*) FROM memory_events").fetchone()[0],0)
  finally:m.close()
 def test_forward_and_reverse_pages_obey_aggregate_byte_budget(self):
  m=ZPCMMemory(Path(self.tmp.name)/"paged.db",max_event_payload_bytes=128,max_page_bytes=130)
  try:
   for i in range(3):
    m.append_domain_event(event_type="x",event_id=f"e{i}",scope="s",
        payload={"text":"x"*70,"i":i},expected_sequence=i)
   forward=list(m.iter_domain_events(event_type="x",scope="s",page_size=10))
   pages=list(m.iter_domain_event_pages(event_type="x",scope="s",page_size=10))
   reverse=list(m.iter_domain_events_reverse(event_type="x",scope="s",page_size=10))
   self.assertEqual(sum(len(page) for page in pages),3)
   self.assertTrue(all(
    sum(len(canonical(event["payload"]).encode("utf-8")) for event in page) <= 130
    for page in pages
   ))
   self.assertEqual([x["event_id"] for x in forward],["e0","e1","e2"])
   self.assertEqual([x["event_id"] for x in reverse],["e2","e1","e0"])
   payload_sizes=[len(canonical({"text":"x"*70,"i":i}).encode("utf-8")) for i in range(3)]
   self.assertTrue(all(size <= 130 for size in payload_sizes))
   self.assertGreater(payload_sizes[0]+payload_sizes[1],130)
   self.assertEqual(m.get_domain_event(event_type="x",scope="s",event_id="e1")["event_id"],"e1")
  finally:m.close()
 def test_persisted_oversized_event_fails_closed_before_decode(self):
  m=ZPCMMemory(Path(self.tmp.name)/"corrupt.db",max_event_payload_bytes=64,max_page_bytes=128)
  try:
   raw='{"text":"'+"x"*100+'"}'
   m.db.execute("INSERT INTO memory_events(event_id,event_type,scope,payload_json,payload_digest,recorded_at) VALUES(?,?,?,?,?,?)",
       ("legacy-large","x","s",raw,"invalid","now"))
   statements=[]
   m.db.set_trace_callback(statements.append)
   try:
    with self.assertRaises(ZPCMError):
     list(m.iter_domain_events(event_type="x",scope="s"))
    with self.assertRaises(ZPCMError):
     m.get_domain_event(event_type="x",scope="s",event_id="legacy-large")
   finally:
    m.db.set_trace_callback(None)
   payload_reads=[sql for sql in statements if "SELECT payload_json FROM memory_events" in sql]
   self.assertEqual(payload_reads,[])
   metadata_reads=[sql for sql in statements if "FROM memory_events" in sql]
   self.assertTrue(metadata_reads)
   self.assertTrue(all("SELECT payload_json" not in sql for sql in metadata_reads))
  finally:m.close()
 def test_invalid_byte_budgets_are_rejected(self):
  for event_limit,page_limit in ((0,1),(True,128),(128,64),(128,True)):
   with self.subTest(event_limit=event_limit,page_limit=page_limit),self.assertRaises(ZPCMError):
    ZPCMMemory(Path(self.tmp.name)/"invalid.db",max_event_payload_bytes=event_limit,max_page_bytes=page_limit)




 def _append_candidate_history_event(self,event_id,payload,expected_sequence):
  return self.m.append_lifecycle_event(
   event_id=event_id,scope="project",payload={
    "schema_version":"e12a6-lifecycle-event-v1",**payload
   },expected_sequence=expected_sequence)

 def test_candidate_history_projection_indexes_registration_and_actions(self):
  candidate={"candidate_id":"rel:alpha","version":1,"evidence_ids":["ev-1"]}
  first=self._append_candidate_history_event(
   "e12a6:candidate:rel:alpha@1",
   {"kind":"candidate_registered","body":{"candidate":candidate}},0)
  second=self._append_candidate_history_event(
   "e12a6:action:act-1",
   {"kind":"action_applied","body":{"action":{
    "action_id":"act-1","candidate_id":"rel:alpha","candidate_version":1,
    "evidence_ids":["ev-2"]}}},first["sequence"])
  self._append_candidate_history_event(
   "e12a6:candidate:rel:beta@1",
   {"kind":"candidate_registered","body":{"candidate":{
    "candidate_id":"rel:beta","version":1,"evidence_ids":[]}}},second["sequence"])
  statements=[]
  self.m.db.set_trace_callback(statements.append)
  try:
   rows=self.m.iter_lifecycle_candidate_history(
    scope="project",candidate_id="rel:alpha",candidate_version=1,limit=10)
  finally:
   self.m.db.set_trace_callback(None)
  self.assertEqual([row["event_id"] for row in rows],[
   "e12a6:candidate:rel:alpha@1","e12a6:action:act-1"])
  self.assertEqual(rows[1]["payload"]["body"]["action"]["action_id"],"act-1")
  payload_page_reads=[sql for sql in statements if "SELECT e.seq,e.event_id,e.event_type,e.scope,e.payload_json," in sql]
  per_event_reads=[sql for sql in statements if "SELECT payload_json FROM memory_events WHERE seq=" in sql]
  self.assertEqual(len(payload_page_reads),1)
  self.assertEqual(per_event_reads,[])
  plan=self.m.db.execute(
   "EXPLAIN QUERY PLAN SELECT event_id FROM e12a6_lifecycle_candidate_history "
   "WHERE scope=? AND candidate_id=? AND candidate_version=? AND sequence>? ORDER BY sequence LIMIT ?",
   ("project","rel:alpha",1,0,10)).fetchall()
  self.assertIn("e12a6_candidate_history_lookup"," ".join(str(row[3]) for row in plan))

 def test_candidate_history_projection_rebuilds_when_metadata_is_missing(self):
  self._append_candidate_history_event(
   "e12a6:candidate:rel:rebuild@1",
   {"kind":"candidate_registered","body":{"candidate":{
    "candidate_id":"rel:rebuild","version":1,"evidence_ids":[]}}},0)
  self.m.db.execute(
   "DELETE FROM e12a6_lifecycle_candidate_history_meta WHERE scope=?",
   ("project",))
  self.m.close()
  self.m=ZPCMMemory(self.path)
  rows=self.m.iter_lifecycle_candidate_history(
   scope="project",candidate_id="rel:rebuild",limit=10)
  self.assertEqual(len(rows),1)
  self.assertEqual(rows[0]["event_id"],"e12a6:candidate:rel:rebuild@1")

 def test_candidate_history_page_is_bounded_and_verifies_event_digest(self):
  self._append_candidate_history_event(
   "e12a6:candidate:rel:bounded@1",
   {"kind":"candidate_registered","body":{"candidate":{
    "candidate_id":"rel:bounded","version":1,"evidence_ids":[]}}},0)
  with self.assertRaisesRegex(ZPCMError,"max_page_bytes"):
   self.m.iter_lifecycle_candidate_history(
    scope="project",candidate_id="rel:bounded",max_page_bytes=1)
  # Simulate offline database corruption, bypassing in-process guards.
  self.m.db.execute("DROP TRIGGER memory_events_reject_update")
  self.m.db.execute(
   "UPDATE memory_events SET payload_json=? WHERE event_id=?",
   ('{"kind":"tampered"}',"e12a6:candidate:rel:bounded@1"))
  with self.assertRaisesRegex(ZPCMError,"digest mismatch"):
   self.m.iter_lifecycle_candidate_history(
    scope="project",candidate_id="rel:bounded",limit=10)


 def test_legacy_action_projection_schema_migrates_nullable_refs(self):
  self.m.db.execute("DROP TRIGGER IF EXISTS e12a6_action_state_insert")
  self.m.db.execute("DROP TABLE e12a6_action_state_projection")
  self.m.db.execute("""
   CREATE TABLE e12a6_action_state_projection(
    scope TEXT NOT NULL, action_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL, candidate_version INTEGER NOT NULL,
    action_json TEXT NOT NULL, source_seq INTEGER NOT NULL,
    PRIMARY KEY(scope,action_id))
  """)
  self.m.close()
  self.m=ZPCMMemory(self.path)
  columns={row["name"]:row for row in self.m.db.execute(
   "PRAGMA table_info(e12a6_action_state_projection)")}
  self.assertEqual(columns["candidate_id"]["notnull"],0)
  self.assertEqual(columns["candidate_version"]["notnull"],0)
  self.m.append_lifecycle_event(
   event_id="e12a6:action:unbound-1",scope="scope",
   payload={"schema_version":"e12a6-lifecycle-event-v1","kind":"action_applied",
    "body":{"action":{"action_id":"unbound-1","candidate_id":None,
     "candidate_version":None,"evidence_ids":[],"action_type":"abstain"}}},
   expected_sequence=0)
  self.assertEqual(
   self.m.get_domain_event(event_type="e12a6_lifecycle",scope="scope",
    event_id="e12a6:action:unbound-1")["event_id"],
   "e12a6:action:unbound-1")
  row=self.m.db.execute(
   "SELECT candidate_id,candidate_version FROM e12a6_action_state_projection "
   "WHERE scope=? AND action_id=?",("scope","unbound-1")).fetchone()
  self.assertIsNone(row["candidate_id"])
  self.assertIsNone(row["candidate_version"])


 def test_current_state_projection_generation_fast_path_skips_history_keysets(self):
  self._append_candidate_history_event(
   "e12a6:candidate:rel:fast@1",
   {"kind":"candidate_registered","body":{"candidate":{
    "candidate_id":"rel:fast","version":1,"evidence_ids":[]}}},0)
  guard=self.m.db.execute(
   "SELECT generation,validated_generation FROM e12a6_current_state_projection_guard "
   "WHERE singleton=1").fetchone()
  self.assertEqual(guard["generation"],guard["validated_generation"])
  statements=[]
  self.m.db.set_trace_callback(statements.append)
  try:
   self.m._ensure_e12a6_candidate_history_projection()
   self.m._ensure_e12a6_current_state_projection()
  finally:
   self.m.db.set_trace_callback(None)
  upper_sql=[sql.upper() for sql in statements]
  self.assertFalse(any(" EXCEPT " in sql for sql in upper_sql))
  self.assertFalse(any(
   "FROM MEMORY_EVENTS WHERE EVENT_TYPE='E12A6_LIFECYCLE'" in sql
   and ("COUNT(" in sql or "MAX(SEQ)" in sql)
   for sql in upper_sql))

 def test_current_state_projection_generation_detects_equal_count_row_replacement(self):
  first=self._append_candidate_history_event(
   "e12a6:candidate:rel:first@1",
   {"kind":"candidate_registered","body":{"candidate":{
    "candidate_id":"rel:first","version":1,"evidence_ids":[]}}},0)
  self._append_candidate_history_event(
   "e12a6:candidate:rel:second@1",
   {"kind":"candidate_registered","body":{"candidate":{
    "candidate_id":"rel:second","version":1,"evidence_ids":[]}}},first["sequence"])
  before=self.m.db.execute(
   "SELECT COUNT(*) FROM e12a6_candidate_state_projection").fetchone()[0]
  self.m.db.execute(
   "DELETE FROM e12a6_candidate_state_projection WHERE scope=? AND candidate_id=?",
   ("project","rel:first"))
  self.m.db.execute(
   "INSERT INTO e12a6_candidate_state_projection("
   "scope,candidate_id,candidate_version,candidate_json,source_seq) VALUES(?,?,?,?,?)",
   ("project","rel:rogue",1,canonical({"candidate_id":"rel:rogue","version":1}),first["sequence"]))
  after=self.m.db.execute(
   "SELECT COUNT(*) FROM e12a6_candidate_state_projection").fetchone()[0]
  self.assertEqual(before,after)
  guard=self.m.db.execute(
   "SELECT generation,validated_generation FROM e12a6_current_state_projection_guard "
   "WHERE singleton=1").fetchone()
  self.assertNotEqual(guard["generation"],guard["validated_generation"])
  self.m.close()
  self.m=ZPCMMemory(self.path)
  ids={row["candidate_id"] for row in self.m.db.execute(
   "SELECT candidate_id FROM e12a6_candidate_state_projection")}
  self.assertEqual(ids,{"rel:first","rel:second"})

 def test_current_state_projection_generation_detects_value_tampering(self):
  self._append_candidate_history_event(
   "e12a6:candidate:rel:tamper@1",
   {"kind":"candidate_registered","body":{"candidate":{
    "candidate_id":"rel:tamper","version":1,"evidence_ids":[]}}},0)
  self.m.db.execute(
   "UPDATE e12a6_candidate_state_projection SET candidate_json=? "
   "WHERE scope=? AND candidate_id=?",
   ("{}","project","rel:tamper"))
  self.m.close()
  self.m=ZPCMMemory(self.path)
  row=self.m.db.execute(
   "SELECT candidate_json FROM e12a6_candidate_state_projection "
   "WHERE scope=? AND candidate_id=?",
   ("project","rel:tamper")).fetchone()
  self.assertEqual(json.loads(row["candidate_json"])["candidate_id"],"rel:tamper")


 def test_current_state_projection_rebuilds_if_guard_trigger_was_removed(self):
  self._append_candidate_history_event(
   "e12a6:candidate:rel:trigger@1",
   {"kind":"candidate_registered","body":{"candidate":{
    "candidate_id":"rel:trigger","version":1,"evidence_ids":[]}}},0)
  self.m.db.execute("DROP TRIGGER e12a6_candidate_projection_guard_update")
  self.m.db.execute(
   "UPDATE e12a6_candidate_state_projection SET candidate_json=? "
   "WHERE scope=? AND candidate_id=?",
   ("{}","project","rel:trigger"))
  self.m.close()
  self.m=ZPCMMemory(self.path)
  row=self.m.db.execute(
   "SELECT candidate_json FROM e12a6_candidate_state_projection "
   "WHERE scope=? AND candidate_id=?",
   ("project","rel:trigger")).fetchone()
  self.assertEqual(json.loads(row["candidate_json"])["candidate_id"],"rel:trigger")
  triggers={row["name"] for row in self.m.db.execute(
   "SELECT name FROM sqlite_master WHERE type='trigger'")}
  self.assertIn("e12a6_candidate_projection_guard_update",triggers)


 def test_current_state_projection_rebuilds_if_meta_trigger_was_removed(self):
  self.m.db.execute("DROP TRIGGER e12a6_current_state_meta_insert_v2")
  self._append_candidate_history_event(
   "e12a6:candidate:rel:meta-trigger@1",
   {"kind":"candidate_registered","body":{"candidate":{
    "candidate_id":"rel:meta-trigger","version":1,"evidence_ids":[]}}},0)
  meta=self.m.db.execute(
   "SELECT initialized_event_count FROM e12a6_current_state_projection_meta "
   "WHERE singleton=1").fetchone()
  self.assertEqual(meta["initialized_event_count"],0)
  self.m.close()
  self.m=ZPCMMemory(self.path)
  meta=self.m.db.execute(
   "SELECT initialized_event_count FROM e12a6_current_state_projection_meta "
   "WHERE singleton=1").fetchone()
  self.assertEqual(meta["initialized_event_count"],1)
  triggers={row["name"] for row in self.m.db.execute(
   "SELECT name FROM sqlite_master WHERE type='trigger'")}
  self.assertIn("e12a6_current_state_meta_insert_v2",triggers)


 def test_candidate_history_projection_generation_detects_equal_count_replacement(self):
  first=self._append_candidate_history_event(
   "e12a6:candidate:rel:history-a@1",
   {"kind":"candidate_registered","body":{"candidate":{
    "candidate_id":"rel:history-a","version":1,"evidence_ids":[]}}},0)
  self._append_candidate_history_event(
   "e12a6:candidate:rel:history-b@1",
   {"kind":"candidate_registered","body":{"candidate":{
    "candidate_id":"rel:history-b","version":1,"evidence_ids":[]}}},first["sequence"])
  before=self.m.db.execute(
   "SELECT COUNT(*) FROM e12a6_lifecycle_candidate_history").fetchone()[0]
  self.m.db.execute(
   "DELETE FROM e12a6_lifecycle_candidate_history WHERE event_id=?",
   ("e12a6:candidate:rel:history-a@1",))
  self.m.db.execute(
   "INSERT INTO e12a6_lifecycle_candidate_history("
   "scope,candidate_id,candidate_version,sequence,event_id,event_kind,action_id,evidence_ids_json) "
   "VALUES(?,?,?,?,?,?,?,?)",
   ("project","rel:rogue",1,first["sequence"],
    "e12a6:candidate:rel:history-a@1","candidate_registered",None,"[]"))
  after=self.m.db.execute(
   "SELECT COUNT(*) FROM e12a6_lifecycle_candidate_history").fetchone()[0]
  self.assertEqual(before,after)
  guard=self.m.db.execute(
   "SELECT generation,validated_generation FROM e12a6_candidate_history_projection_guard "
   "WHERE singleton=1").fetchone()
  self.assertNotEqual(guard["generation"],guard["validated_generation"])
  self.m.close()
  self.m=ZPCMMemory(self.path)
  rows=self.m.db.execute(
   "SELECT candidate_id FROM e12a6_lifecycle_candidate_history ORDER BY sequence").fetchall()
  self.assertEqual({row["candidate_id"] for row in rows},{"rel:history-a","rel:history-b"})

 def test_candidate_history_projection_rebuilds_if_guard_trigger_is_missing(self):
  self._append_candidate_history_event(
   "e12a6:candidate:rel:history-trigger@1",
   {"kind":"candidate_registered","body":{"candidate":{
    "candidate_id":"rel:history-trigger","version":1,"evidence_ids":[]}}},0)
  self.m.db.execute("DROP TRIGGER e12a6_candidate_history_guard_update")
  self.m.db.execute(
   "UPDATE e12a6_lifecycle_candidate_history SET candidate_id=? WHERE event_id=?",
   ("rel:tampered","e12a6:candidate:rel:history-trigger@1"))
  self.m.close()
  self.m=ZPCMMemory(self.path)
  row=self.m.db.execute(
   "SELECT candidate_id FROM e12a6_lifecycle_candidate_history WHERE event_id=?",
   ("e12a6:candidate:rel:history-trigger@1",)).fetchone()
  self.assertEqual(row["candidate_id"],"rel:history-trigger")
  triggers={row["name"] for row in self.m.db.execute(
   "SELECT name FROM sqlite_master WHERE type='trigger'")}
  self.assertIn("e12a6_candidate_history_guard_update",triggers)

 def test_candidate_history_batch_append_advances_projection_checkpoint(self):
  events=[
   {"event_id":"e12a6:candidate:batch-a@1","payload":{
    "schema_version":"e12a6-lifecycle-event-v1","kind":"candidate_registered",
    "body":{"candidate":{"candidate_id":"batch-a","version":1,"evidence_ids":[]}}}},
   {"event_id":"e12a6:candidate:batch-b@1","payload":{
    "schema_version":"e12a6-lifecycle-event-v1","kind":"candidate_registered",
    "body":{"candidate":{"candidate_id":"batch-b","version":1,"evidence_ids":[]}}}},
  ]
  self.m.append_lifecycle_events(events=events,scope="project",expected_sequence=0)
  guard=self.m.db.execute(
   "SELECT generation,validated_generation FROM e12a6_candidate_history_projection_guard "
   "WHERE singleton=1").fetchone()
  self.assertEqual(guard["generation"],guard["validated_generation"])


 def test_direct_lifecycle_log_insert_invalidates_candidate_history_index(self):
  payload={
   "schema_version":"e12a6-lifecycle-event-v1",
   "kind":"candidate_registered",
   "body":{"candidate":{"candidate_id":"rel:direct","version":1,"evidence_ids":[]}},
  }
  self.m._append(
   "e12a6:candidate:rel:direct@1","e12a6_lifecycle","project",payload)
  guard=self.m.db.execute(
   "SELECT generation,validated_generation FROM e12a6_candidate_history_projection_guard "
   "WHERE singleton=1").fetchone()
  self.assertNotEqual(guard["generation"],guard["validated_generation"])
  self.m.close()
  self.m=ZPCMMemory(self.path)
  rows=self.m.iter_lifecycle_candidate_history(
   scope="project",candidate_id="rel:direct",limit=10)
  self.assertEqual(len(rows),1)
  self.assertEqual(rows[0]["event_id"],"e12a6:candidate:rel:direct@1")


 def test_replay_only_lifecycle_batch_does_not_accept_corrupt_projection(self):
  payload={
   "schema_version":"e12a6-lifecycle-event-v1",
   "kind":"candidate_registered",
   "body":{"candidate":{"candidate_id":"batch-replay","version":1,"evidence_ids":[]}},
  }
  event_id="e12a6:candidate:batch-replay@1"
  self.m.append_lifecycle_event(
   event_id=event_id,scope="project",payload=payload,expected_sequence=0)
  self.m.db.execute(
   "UPDATE e12a6_lifecycle_candidate_history SET candidate_id=? WHERE event_id=?",
   ("tampered",event_id))
  before=self.m.db.execute(
   "SELECT generation,validated_generation FROM e12a6_candidate_history_projection_guard "
   "WHERE singleton=1").fetchone()
  self.assertNotEqual(before["generation"],before["validated_generation"])
  replay=self.m.append_lifecycle_events(
   events=[{"event_id":event_id,"payload":payload}],scope="project",expected_sequence=1)
  self.assertTrue(replay[0]["replayed"])
  after=self.m.db.execute(
   "SELECT generation,validated_generation FROM e12a6_candidate_history_projection_guard "
   "WHERE singleton=1").fetchone()
  self.assertNotEqual(after["generation"],after["validated_generation"])


 def test_candidate_history_projection_rebuilds_if_guard_row_is_missing(self):
  self._append_candidate_history_event(
   "e12a6:candidate:rel:guard-row@1",
   {"kind":"candidate_registered","body":{"candidate":{
    "candidate_id":"rel:guard-row","version":1,"evidence_ids":[]}}},0)
  self.m.db.execute(
   "DELETE FROM e12a6_candidate_history_projection_guard WHERE singleton=1")
  self.m.db.execute(
   "UPDATE e12a6_lifecycle_candidate_history SET candidate_id=? WHERE event_id=?",
   ("tampered","e12a6:candidate:rel:guard-row@1"))
  self.m.close()
  self.m=ZPCMMemory(self.path)
  row=self.m.db.execute(
   "SELECT candidate_id FROM e12a6_lifecycle_candidate_history WHERE event_id=?",
   ("e12a6:candidate:rel:guard-row@1",)).fetchone()
  self.assertEqual(row["candidate_id"],"rel:guard-row")

 def test_current_state_projection_rebuilds_if_guard_row_is_missing(self):
  self._append_candidate_history_event(
   "e12a6:candidate:rel:current-guard-row@1",
   {"kind":"candidate_registered","body":{"candidate":{
    "candidate_id":"rel:current-guard-row","version":1,"evidence_ids":[]}}},0)
  self.m.db.execute(
   "DELETE FROM e12a6_current_state_projection_guard WHERE singleton=1")
  self.m.db.execute(
   "UPDATE e12a6_candidate_state_projection SET candidate_json=? "
   "WHERE scope=? AND candidate_id=?",
   ("{}","project","rel:current-guard-row"))
  self.m.close()
  self.m=ZPCMMemory(self.path)
  row=self.m.db.execute(
   "SELECT candidate_json FROM e12a6_candidate_state_projection "
   "WHERE scope=? AND candidate_id=?",
   ("project","rel:current-guard-row")).fetchone()
  self.assertEqual(json.loads(row["candidate_json"])["candidate_id"],"rel:current-guard-row")



 def test_native_prediction_receipt_consumption_is_domain_separated_atomic_and_rebuildable(self):
  expression=canonical({"schema":"cpg-ei-native-prediction@1","semantic_status":"HYPOTHESIS_ONLY","node":"x","scope":"project","input_digest":"a"*64,"track_id":"track-native","reveal_event_ids":["ev:native-receipt"]})
  candidate_id="rel:native-receipt"
  evidence_id="ev:native-receipt"
  receipt_id="native-receipt-1"
  nonce="native-nonce-1"
  body={
   "receipt_id":receipt_id,"nonce":nonce,"scope":"project",
   "candidate_id":candidate_id,"candidate_version":1,
   "candidate_digest":hashlib.sha256(expression.encode()).hexdigest(),
   "input_digest":"a"*64,"split":"SUPPORT",
  }
  events=[
   {"event_id":f"e12a6:evidence:{evidence_id}","payload":{
    "schema_version":"e12a6-lifecycle-event-v1","kind":"evidence_registered",
    "body":{"evidence":{"evidence_id":evidence_id,"split_role":"train"}}}},
   {"event_id":f"e12a6:candidate:{candidate_id}@1","payload":{
    "schema_version":"e12a6-lifecycle-event-v1","kind":"candidate_registered",
    "body":{"candidate":{"candidate_id":candidate_id,"version":1,
     "canonical_expression":expression,"evidence_ids":[evidence_id],"state":"observed","proposer_family":"track-native"}}}},
   {"event_id":f"e12a6:native-prediction-receipt-consumed:{receipt_id}","payload":{
    "schema_version":"e12a6-lifecycle-event-v1","kind":"native_prediction_receipt_consumed","body":body}},
  ]
  receipts=self.m.append_lifecycle_events(events=events,scope="project",expected_sequence=0)
  self.assertEqual(len(receipts),3)
  row=self.m.db.execute(
   "SELECT receipt_id,nonce,candidate_digest,input_digest,split FROM e12a6_native_prediction_receipt_consumptions WHERE receipt_id=?",
   (receipt_id,)).fetchone()
  self.assertEqual(tuple(row),(receipt_id,nonce,body["candidate_digest"],body["input_digest"],"SUPPORT"))
  replay=self.m.append_lifecycle_events(events=events,scope="project",expected_sequence=0)
  self.assertTrue(all(item["replayed"] for item in replay))
  self.m._rebuild_native_prediction_receipt_index(force=True)
  self.assertEqual(self.m.db.execute(
   "SELECT COUNT(*) FROM e12a6_native_prediction_receipt_consumptions").fetchone()[0],1)
  self.assertEqual(self.m.db.execute(
   "SELECT COUNT(*) FROM e12a6_authorization_consumptions").fetchone()[0],0)

 def test_native_prediction_receipt_consumption_rejects_digest_or_split_mismatch_atomically(self):
  expression=canonical({"schema":"cpg-ei-native-prediction@1","semantic_status":"HYPOTHESIS_ONLY","node":"x","scope":"project","input_digest":"c"*64,"track_id":"track-native","reveal_event_ids":["ev:native-invalid"]})
  candidate_id="rel:native-invalid"
  evidence_id="ev:native-invalid"
  body={"receipt_id":"native-invalid-1","nonce":"native-invalid-nonce","scope":"project",
   "candidate_id":candidate_id,"candidate_version":1,"candidate_digest":"b"*64,
   "input_digest":"c"*64,"split":"SUPPORT"}
  events=[
   {"event_id":f"e12a6:evidence:{evidence_id}","payload":{"schema_version":"e12a6-lifecycle-event-v1",
    "kind":"evidence_registered","body":{"evidence":{"evidence_id":evidence_id,"split_role":"gate_dev"}}}},
   {"event_id":f"e12a6:candidate:{candidate_id}@1","payload":{"schema_version":"e12a6-lifecycle-event-v1",
    "kind":"candidate_registered","body":{"candidate":{"candidate_id":candidate_id,"version":1,
    "canonical_expression":expression,"evidence_ids":[evidence_id],"state":"observed","proposer_family":"track-native"}}}},
   {"event_id":"e12a6:native-prediction-receipt-consumed:native-invalid-1","payload":{
    "schema_version":"e12a6-lifecycle-event-v1","kind":"native_prediction_receipt_consumed","body":body}},
  ]
  with self.assertRaisesRegex(ZPCMError,"candidate digest mismatch|evidence identity or split mismatch"):
   self.m.append_lifecycle_events(events=events,scope="project",expected_sequence=0)
  self.assertEqual(self.m.db.execute("SELECT COUNT(*) FROM memory_events").fetchone()[0],0)
  self.assertEqual(self.m.db.execute("SELECT COUNT(*) FROM e12a6_native_prediction_receipt_consumptions").fetchone()[0],0)

if __name__=="__main__":unittest.main()
