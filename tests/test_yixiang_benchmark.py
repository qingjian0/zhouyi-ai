import unittest, json, tempfile, io
from contextlib import redirect_stdout, redirect_stderr
from prototype.yixiang_benchmark_report import build_report, main
from pathlib import Path
from prototype.yixiang_benchmark import validate_case,validate_dataset,evaluate_predictions,group_leakage
def make_case(cid,decision="accept",lineage=("work-a:edition-1",),split="train",scope=("context fixed",)):
 return {"claim_kind":"argumentative_analogy","case_id":cid,"source_lineage":list(lineage),"source_status":"synthetic_fixture","target_claim":"Test whether a proposed relation transfers to a target claim.","relation_families":["structural"],"shared_basis":["same relation topology"],"non_shared_basis":["different physical substrate"],"scope_conditions":list(scope),"required_invariants":["edge direction preserved"],"known_counterexamples":[],"causal_status":"unknown","evidence_refs":["fixture:"+cid],"independence_group":"fixture-group-"+cid,"gold_decision":decision,"gold_rationale":"Synthetic gold label; uncertainty is documented for abstention.","label_status":"fixture_expected","reviewers":[],"split_group":split}
class BenchmarkContractTests(unittest.TestCase):
 def test_report_builder_marks_fixture_evaluation_and_leakage(self):
  cases=[make_case("a")]
  report=build_report(cases,[{"case_id":"a","decision":"accept"}],allow_fixture_expected=True)
  self.assertEqual(report["scores"]["evaluation_basis"],"fixture_expected")
  self.assertEqual(report["leakage"]["source_lineage"]["leakage_count"],0)
 def test_report_cli_reads_json_and_emits_report(self):
  root=Path(__file__).resolve().parents[1]
  cases_path=root/"data/yixiang_benchmark_synthetic.v0.1.json"
  with tempfile.TemporaryDirectory() as directory:
   predictions_path=Path(directory)/"predictions.json"
   predictions_path.write_text("[]",encoding="utf-8")
   output=io.StringIO()
   with redirect_stdout(output):
    code=main(["--cases",str(cases_path),"--predictions",str(predictions_path),"--allow-fixture-expected"])
   self.assertEqual(code,0)
   self.assertIn('"evaluation_basis": "fixture_expected"',output.getvalue())
 def test_valid_case_and_dataset(self): validate_case(make_case("a")); validate_dataset([make_case("a"),make_case("b")])
 def test_committed_synthetic_fixture_dataset(self):
  root=Path(__file__).resolve().parents[1]
  cases=json.loads((root/"data/yixiang_benchmark_synthetic.v0.1.json").read_text(encoding="utf-8"))
  validate_dataset(cases)
  self.assertEqual(len(cases),47)
  self.assertTrue({"same-013", "same-014", "same-015", "same-016", "same-017", "same-018", "same-019", "same-020", "same-021", "same-022"}.issubset({c["case_id"] for c in cases}))
  self.assertTrue({"dyn-023", "dyn-024", "dyn-025", "dyn-026", "dyn-027", "dyn-028", "dyn-029", "dyn-030"}.issubset({c["case_id"] for c in cases}))
  self.assertTrue({"dyn-031", "dyn-032", "dyn-033", "dyn-034", "dyn-035", "dyn-036"}.issubset({c["case_id"] for c in cases}))
  self.assertTrue({"dyn-037", "dyn-038", "dyn-039"}.issubset({c["case_id"] for c in cases}))
  self.assertEqual({c["split_group"] for c in cases},{"train","dev","test","holdout"})
  self.assertEqual({c["claim_kind"] for c in cases},{"taxonomic_similarity","argumentative_analogy","action_outcome","practical_utility","symbolic_correspondence","correlative_causation"})
 def test_dimension_limited_and_necessary_component_transfer_fixtures(self):
  root=Path(__file__).resolve().parents[1]
  cases=json.loads((root/"data/yixiang_benchmark_synthetic.v0.1.json").read_text(encoding="utf-8"))
  by_id={case["case_id"]:case for case in cases}
  self.assertEqual(by_id["dyn-046"]["gold_decision"],"reject")
  self.assertEqual(by_id["dyn-047"]["gold_decision"],"reject")
  self.assertIn("a selected circular-form resemblance",by_id["dyn-046"]["shared_basis"])
  self.assertIn("necessary-to-sufficient inference",by_id["dyn-047"]["gold_rationale"])
  self.assertEqual(by_id["dyn-046"]["split_group"],"holdout")
  self.assertEqual(by_id["dyn-047"]["split_group"],"holdout")
 def test_dynamic_context_fixture_expected_decisions(self):
  root=Path(__file__).resolve().parents[1]
  cases=json.loads((root/"data/yixiang_benchmark_synthetic.v0.1.json").read_text(encoding="utf-8"))
  by_id={case["case_id"]:case for case in cases}
  expected={"dyn-023":"conditional","dyn-024":"accept","dyn-025":"reject","dyn-026":"conditional","dyn-027":"conditional","dyn-028":"abstain","dyn-029":"abstain","dyn-030":"abstain"}
  self.assertEqual({key:by_id[key]["gold_decision"] for key in expected},expected)
  self.assertTrue(all(by_id[key]["source_status"]=="synthetic_fixture" and by_id[key]["label_status"]=="fixture_expected" for key in expected))
  expected_scale={"dyn-031":"abstain","dyn-032":"conditional","dyn-033":"reject","dyn-034":"conditional","dyn-035":"abstain","dyn-036":"abstain"}
  self.assertEqual({key:by_id[key]["gold_decision"] for key in expected_scale},expected_scale)
 def test_cross_domain_resonance_and_delayed_utility_fixtures(self):
  root=Path(__file__).resolve().parents[1]
  cases=json.loads((root/"data/yixiang_benchmark_synthetic.v0.1.json").read_text(encoding="utf-8"))
  by_id={case["case_id"]:case for case in cases}
  expected={"dyn-037":"abstain","dyn-038":"reject","dyn-039":"conditional"}
  self.assertEqual({key:by_id[key]["gold_decision"] for key in expected},expected)
  self.assertEqual(by_id["dyn-037"]["causal_status"],"symbolic")
  self.assertEqual(by_id["dyn-038"]["causal_status"],"unknown")
  self.assertIn("long-term effectiveness", by_id["dyn-039"]["gold_rationale"])

 def test_six_claim_kinds_have_explicit_fixture_coverage(self):
  root=Path(__file__).resolve().parents[1]
  cases=json.loads((root/"data/yixiang_benchmark_synthetic.v0.1.json").read_text(encoding="utf-8"))
  by_id={case["case_id"]:case for case in cases}
  expected={
   "dyn-037":("symbolic_correspondence","abstain"),
   "dyn-038":("argumentative_analogy","reject"),
   "dyn-039":("practical_utility","conditional"),
   "dyn-040":("taxonomic_similarity","reject"),
   "dyn-041":("action_outcome","abstain"),
   "dyn-042":("correlative_causation","abstain"),
   "dyn-043":("taxonomic_similarity","reject"),
   "dyn-044":("taxonomic_similarity","reject"),
   "dyn-045":("taxonomic_similarity","reject"),
  }
  self.assertEqual({key:(by_id[key]["claim_kind"],by_id[key]["gold_decision"]) for key in expected},expected)
  report=evaluate_predictions(cases,[],allow_fixture_expected=True)
  self.assertEqual(set(report["by_claim_kind"]),{"taxonomic_similarity","argumentative_analogy","action_outcome","practical_utility","symbolic_correspondence","correlative_causation"})
  self.assertTrue(all("confusion_matrix" in value and "macro_f1" in value for value in report["by_claim_kind"].values()))

 def test_unknown_claim_kind_rejected(self):
  case=make_case("bad-kind"); case["claim_kind"]="blended_similarity"
  with self.assertRaisesRegex(ValueError,"claim_kind"): validate_case(case)

 def test_non_string_case_keys_rejected(self):
  c=make_case("a"); c[7]="bad-key"
  with self.assertRaisesRegex(ValueError,"keys must be strings"): validate_case(c)
 def test_invalid_split_group_rejected(self):
  c=make_case("a",split="validation")
  with self.assertRaisesRegex(ValueError,"split_group"): validate_dataset([c])
 def test_unknown_field_rejected(self):
  c=make_case("a"); c["similarity_score"]=0.9
  with self.assertRaisesRegex(ValueError,"unknown fields"): validate_case(c)
 def test_conditional_requires_scope(self):
  with self.assertRaisesRegex(ValueError,"scope_conditions"): validate_case(make_case("a","conditional",scope=()))
 def test_synthetic_requires_fixture_reference(self):
  c=make_case("a"); c["evidence_refs"]=["paper:123"]
  with self.assertRaisesRegex(ValueError,"fixture:"): validate_case(c)
 def test_duplicate_ids_rejected(self):
  with self.assertRaisesRegex(ValueError,"globally unique"): validate_dataset([make_case("a"),make_case("a")])
 def test_fixture_scoring_requires_explicit_opt_in(self):
  with self.assertRaisesRegex(ValueError,"allow_fixture_expected"):
   evaluate_predictions([make_case("a")],[])
  result=evaluate_predictions([make_case("a")],[],allow_fixture_expected=True)
  self.assertEqual(result["evaluation_basis"],"fixture_expected")
 def test_pending_review_never_scored_as_gold(self):
  c=make_case("a"); c["source_status"]="critical_edition"; c["label_status"]="pending_review"; c["reviewers"]=[]
  with self.assertRaisesRegex(ValueError,"pending_review"): evaluate_predictions([c],[])
 def test_adjudicated_gold_is_scoreable(self):
  c=make_case("a"); c["source_status"]="critical_edition"; c["label_status"]="adjudicated"; c["reviewers"]=["r1","r2"]
  result=evaluate_predictions([c],[{"case_id":"a","decision":"accept"}])
  self.assertEqual(result["evaluation_basis"],"adjudicated")
 def test_mixed_label_status_populations_rejected(self):
  a=make_case("a"); b=make_case("b"); b["source_status"]="critical_edition"; b["label_status"]="pending_review"; b["reviewers"]=[]
  with self.assertRaisesRegex(ValueError,"pending_review"): evaluate_predictions([a,b],[])
 def test_accept_requires_shared_basis(self):
  c=make_case("a"); c["shared_basis"]=[]
  with self.assertRaisesRegex(ValueError,"shared_basis"): validate_case(c)
 def test_missing_prediction_counts_as_abstain(self):
  cases=[make_case("a","accept"),make_case("b","reject"),make_case("c","abstain")]
  r=evaluate_predictions(cases,[{"case_id":"a","decision":"accept"},{"case_id":"b","decision":"accept"}],allow_fixture_expected=True)
  self.assertEqual(r["n"],3); self.assertAlmostEqual(r["accuracy"],2/3); self.assertEqual(r["missing_predictions"],1); self.assertEqual(r["confusion_matrix"]["abstain"]["abstain"],1); self.assertAlmostEqual(r["abstention_coverage"],1/3); self.assertAlmostEqual(r["selective_coverage"],2/3); self.assertAlmostEqual(r["selective_risk"],0.5); self.assertIn("macro_f1",r["by_relation_family"]["structural"]); self.assertIn("confusion_matrix",r["by_relation_family"]["structural"]); self.assertIn("by_claim_kind",r)
 def test_unknown_and_duplicate_predictions_rejected(self):
  with self.assertRaisesRegex(ValueError,"unknown case_id"): evaluate_predictions([make_case("a")],[{"case_id":"x","decision":"accept"}],allow_fixture_expected=True)
  with self.assertRaisesRegex(ValueError,"duplicate prediction"): evaluate_predictions([make_case("a")],[{"case_id":"a","decision":"accept"},{"case_id":"a","decision":"reject"}],allow_fixture_expected=True)
 def test_lineage_leakage_detected(self):
  cs=[make_case("a",lineage=("shared-work-edition",),split="train"),make_case("b",lineage=("shared-work-edition",),split="test")]
  self.assertEqual(group_leakage(cs)["leakage_groups"],["shared-work-edition"])
 def test_malformed_enum_types_raise_value_error(self):
  for field in ("source_status","causal_status","gold_decision"):
   c=make_case("a"); c[field]=[]
   with self.subTest(field=field):
    with self.assertRaises(ValueError): validate_case(c)
  with self.assertRaises(ValueError):
   evaluate_predictions([make_case("a")],[{"case_id":"a","decision":[]}],allow_fixture_expected=True)
 def test_synthetic_fixture_cannot_claim_reviewers(self):
  c=make_case("a"); c["reviewers"]=["reviewer-a","reviewer-b"]
  with self.assertRaisesRegex(ValueError,"cannot claim reviewer identities"): validate_case(c)
 def test_adjudicated_labels_require_two_reviewers(self):
  c=make_case("a"); c["source_status"]="critical_edition"; c["label_status"]="adjudicated"; c["reviewers"]=["reviewer-a"]
  with self.assertRaisesRegex(ValueError,"two distinct reviewer IDs"): validate_case(c)
  c["reviewers"]=["reviewer-a","reviewer-b"]; validate_case(c)
 def test_invalid_label_status_and_group_key_rejected(self):
  c=make_case("a"); c["label_status"]=[]
  with self.assertRaises(ValueError): validate_case(c)
  with self.assertRaisesRegex(ValueError,"unsupported grouping field"): group_leakage([make_case("a")],group_field="split_group")
 def test_independence_group_leakage_detected(self):
  a=make_case("a",split="train"); b=make_case("b",split="test")
  a["independence_group"]=b["independence_group"]="same-source-family"
  self.assertEqual(group_leakage([a,b],group_field="independence_group")["leakage_count"],1)
 def test_abstention_is_valid_gold(self):
  validate_case(make_case("a","abstain"))
  c=make_case("short","abstain"); c["gold_rationale"]="unclear"
  with self.assertRaisesRegex(ValueError,"abstain rationale"):
   validate_case(c)
 def test_schema_declares_python_fixture_and_abstention_constraints(self):
  root=Path(__file__).resolve().parents[1]
  schema=json.loads((root/"schemas/yixiang-benchmark-case.schema.json").read_text(encoding="utf-8"))
  rendered=json.dumps(schema)
  self.assertIn('"minContains": 1',rendered)
  self.assertIn('"minLength": 20',rendered)
  self.assertIn("ai_review_provenance",schema["properties"])
  self.assertIn("aiReviewRecord",schema["$defs"])
if __name__=="__main__": unittest.main()
