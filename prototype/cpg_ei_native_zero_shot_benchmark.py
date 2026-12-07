"""Synthetic, source-family-disjoint compositional transfer benchmark.
This measures controlled mechanism learning, not ancient-text semantics or Gold cognition.
"""
import argparse, itertools, json, math, random
from pathlib import Path
from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_foundation import NativeStructureEncoder, NativeCompositionQuery

PRIMITIVES=tuple(range(8))
LEGACY_V1_V2_HELD_OUT_TRIPLES=(
    (0,1,2),(1,3,5),(2,4,6),(0,3,7),(1,4,7),(2,5,6),(3,4,5),
)
VALIDATION_TRIPLES=(
    (2,5,7),(0,1,7),(1,2,6),(2,3,5),(0,2,7),(0,2,3),
)
LOCKED_TEST_TRIPLES=(
    (2,4,7),(3,6,7),(1,3,4),(0,3,5),(3,4,7),(2,6,7),
    (0,2,5),(1,6,7),(0,3,6),(4,5,7),(0,4,7),(2,3,4),
)
NATIVE_LR_CANDIDATES=(0.025,0.05,0.1,0.2)
MLP_LR_CANDIDATES=(0.02,0.035,0.05)
FAMILY_FEATURES={
    "source-A":("domain-A","material-A"),
    "source-B":("domain-B","material-B"),
    "source-C":("domain-A","material-B"),
    "source-D":("domain-B","material-A"),
}
def label(seq):
    a,b,c=seq
    return ((a+1)*(b+2)+2*(c+1)+a*c)%3

def family_graph(family):
    if family not in FAMILY_FEATURES:
        raise ValueError(f"unknown synthetic source family: {family}")
    domain,material=FAMILY_FEATURES[family]
    evidence=tuple(EvidenceRef(f"{family}-e{i}",f"source-{family}",family,
        f"synthetic-record-{i}","CC0-1.0",True) for i in PRIMITIVES)
    symbols=tuple(Symbol(f"{family}-s{i}",domain,"primitive-node",
        (("material",material),),(f"{family}-e{i}",)) for i in PRIMITIVES)
    relations=tuple(Relation(f"{family}-r{i}",f"primitive-{i}",
        (("source",f"{family}-s{i}"),("target",f"{family}-s{(i+1)%len(PRIMITIVES)}")),
        (f"{family}-e{i}",)) for i in PRIMITIVES)
    graph=SymbolGraph(evidence,symbols,relations); graph.validate(); return graph

def merge_graphs(graphs):
    graph=SymbolGraph(tuple(x for g in graphs for x in g.evidence),
        tuple(x for g in graphs for x in g.symbols),
        tuple(x for g in graphs for x in g.relations))
    graph.validate(); return graph

def permutations(excluded=None):
    return tuple(s for s in itertools.permutations(PRIMITIVES,3)
        if excluded is None or tuple(sorted(s))!=tuple(sorted(excluded)))

def examples(family,sequences):
    return tuple((family,tuple(s),label(tuple(s))) for s in sequences)

def softmax(logits):
    peak=max(logits); vals=[math.exp(x-peak) for x in logits]; total=sum(vals)
    return [x/total for x in vals]

def native_train(model,graph,rows,epochs,seed,lr=0.025,l2=1e-5):
    rng=random.Random(seed); losses=[]
    for _ in range(epochs):
        order=list(range(len(rows))); rng.shuffle(order); total=0.0
        for index in order:
            family,seq,target=rows[index]; ids=tuple(f"{family}-r{i}" for i in seq)
            features,_s,_b,_c,_t,cache=model._forward_cache(graph,ids,())
            probs=softmax([model.output_bias[c]+sum(w*x for w,x in zip(model.output_weights[c],features)) for c in range(3)])
            total-=math.log(max(1e-12,probs[target])); delta=probs[:]; delta[target]-=1
            grad=[sum(model.output_weights[c][j]*delta[c] for c in range(3)) for j in range(model.feature_count)]
            for c in range(3):
                for j,x in enumerate(features):
                    w=model.output_weights[c][j]; model.output_weights[c][j]-=lr*(delta[c]*x+l2*w)
                model.output_bias[c]-=lr*delta[c]
            model._backprop_core(cache,grad,learning_rate=lr,l2=l2)
        losses.append(total/len(rows))
    model.trained_examples+=len(rows); model.epochs+=epochs; model._assert_finite_parameters()
    return losses

class PositionMLP:
    """Ordinary one-hidden-layer MLP; receives the same primitive and family factors as Classiang."""
    def __init__(self,seed,hidden=None):
        rng=random.Random(seed); self.input_dim=3*len(PRIMITIVES)+4
        self.hidden=hidden or max(32,4*len(PRIMITIVES))
        self.w1=[[rng.uniform(-.15,.15) for _ in range(self.input_dim)] for _ in range(self.hidden)]
        self.b1=[0.]*self.hidden
        self.w2=[[rng.uniform(-.15,.15) for _ in range(self.hidden)] for _ in range(3)]
        self.b2=[0.]*3
    @staticmethod
    def encode(seq,family):
        width=len(PRIMITIVES); x=[0.]*(3*width+4)
        for p,r in enumerate(seq): x[p*width+r]=1.
        domain,material=FAMILY_FEATURES[family]
        x[3*width+(0 if domain=="domain-A" else 1)]=1.
        x[3*width+2+(0 if material=="material-A" else 1)]=1.
        return x
    def forward(self,seq,family):
        x=self.encode(seq,family)
        h=[math.tanh(self.b1[i]+sum(w*v for w,v in zip(self.w1[i],x))) for i in range(self.hidden)]
        return x,h,softmax([self.b2[c]+sum(w*v for w,v in zip(self.w2[c],h)) for c in range(3)])
    def predict_proba(self,seq,family): return self.forward(seq,family)[2]
    def fit(self,rows,epochs,seed,lr=.035,l2=1e-5):
        rng=random.Random(seed); losses=[]
        for _ in range(epochs):
            order=list(range(len(rows))); rng.shuffle(order); total=0.
            for ix in order:
                family,seq,target=rows[ix]; x,h,p=self.forward(seq,family)
                total-=math.log(max(1e-12,p[target])); d2=p[:]; d2[target]-=1
                dh=[sum(self.w2[c][j]*d2[c] for c in range(3)) for j in range(self.hidden)]
                for c in range(3):
                    for j in range(self.hidden):
                        w=self.w2[c][j]; self.w2[c][j]-=lr*(d2[c]*h[j]+l2*w)
                    self.b2[c]-=lr*d2[c]
                for j in range(self.hidden):
                    d1=dh[j]*(1-h[j]*h[j])
                    for k in range(self.input_dim):
                        w=self.w1[j][k]; self.w1[j][k]-=lr*(d1*x[k]+l2*w)
                    self.b1[j]-=lr*d1
            losses.append(total/len(rows))
        return losses


def metrics(rows):
    confusion=[[0]*3 for _ in range(3)]; loss=0.; confidence=[]
    for target,p in rows:
        pred=max(range(3),key=p.__getitem__); confusion[target][pred]+=1
        loss-=math.log(max(1e-12,p[target])); confidence.append((max(p),float(pred==target)))
    f1=[]
    for c in range(3):
        tp=confusion[c][c]; fp=sum(confusion[r][c] for r in range(3) if r!=c)
        fn=sum(confusion[c][j] for j in range(3) if j!=c); den=2*tp+fp+fn
        f1.append(2*tp/den if den else 0.)
    ece=0.
    for bucket in range(5):
        members=[x for x in confidence if min(4,int(x[0]*5))==bucket]
        if members: ece+=len(members)/len(rows)*abs(sum(x[0] for x in members)/len(members)-sum(x[1] for x in members)/len(members))
    return {"count":len(rows),"accuracy":sum(confusion[i][i] for i in range(3))/len(rows),
        "macro_f1":sum(f1)/3,"log_loss":loss/len(rows),
        "expected_calibration_error_5_bins":ece,"confusion_matrix":confusion}

MOD3_POLYNOMIAL_TERMS=("bias","a","b","c","a*b","a*c","b*c")

def mod3_polynomial_features(seq):
    a,b,c=seq
    return (1,a,b,c,a*b,a*c,b*c)

def recover_mod3_polynomial_rule(rows):
    """Recover a low-degree mod-3 rule from training labels only."""
    features=[mod3_polynomial_features(seq) for _family,seq,_target in rows]
    targets=[target for _family,_seq,target in rows]
    solutions=[]
    for coefficients in itertools.product(range(3),repeat=len(MOD3_POLYNOMIAL_TERMS)):
        if all(sum(weight*value for weight,value in zip(coefficients,row))%3==target
               for row,target in zip(features,targets)):
            solutions.append(tuple(coefficients))
    return tuple(solutions)

def mod3_rule_predictions(rows,coefficients):
    predictions=[]
    for _family,seq,target in rows:
        predicted=sum(weight*value for weight,value in
            zip(coefficients,mod3_polynomial_features(seq)))%3
        predictions.append((tuple(sorted(seq)),target,
            [1.0 if class_id==predicted else 0.0 for class_id in range(3)]))
    return predictions

def run_benchmark(seeds=(17,29,43),epochs=100):
    if not seeds or epochs<1: raise ValueError("seeds and positive epochs are required")
    val_sets={tuple(sorted(x)) for x in VALIDATION_TRIPLES}
    test_sets={tuple(sorted(x)) for x in LOCKED_TEST_TRIPLES}
    legacy_sets={tuple(sorted(x)) for x in LEGACY_V1_V2_HELD_OUT_TRIPLES}
    if val_sets & test_sets or (val_sets|test_sets)&legacy_sets:
        raise AssertionError("V3 held-out compositions overlap each other or prior V1/V2 holdouts")
    all_triples=set(itertools.combinations(PRIMITIVES,3))
    train_triples=all_triples-val_sets-test_sets-legacy_sets
    train_seq=tuple(s for triple in sorted(train_triples) for s in itertools.permutations(triple,3))
    val_seq=tuple(s for triple in VALIDATION_TRIPLES for s in itertools.permutations(triple,3))
    test_seq=tuple(s for triple in LOCKED_TEST_TRIPLES for s in itertools.permutations(triple,3))
    train_families=("source-A","source-B")
    train_graph=merge_graphs(tuple(family_graph(f) for f in train_families))
    val_graph=family_graph("source-C"); test_graph=family_graph("source-D")
    train=tuple(x for family in train_families for x in examples(family,train_seq))
    val=examples("source-C",val_seq); test=examples("source-D",test_seq)
    train_combos={tuple(sorted(x[1])) for x in train}
    if train_combos & {tuple(sorted(x[1])) for x in val+test}:
        raise AssertionError("held-out composition leaked")
    if {x[0] for x in train} & {x[0] for x in test}:
        raise AssertionError("test family leaked")
    seen_pairs={tuple(sorted(pair)) for _f,seq,_y in train for pair in itertools.combinations(seq,2)}
    expected_pairs={tuple(x) for x in itertools.combinations(PRIMITIVES,2)}
    if seen_pairs!=expected_pairs:
        raise AssertionError("primitive-pair coverage incomplete")
    if set().union(*(set(seq) for _f,seq,_y in train))!=set(PRIMITIVES):
        raise AssertionError("training primitive coverage incomplete")
    if len(train_graph.relations)!=2*len(PRIMITIVES):
        raise AssertionError("training graph contains non-training-family relations")
    train_features={FAMILY_FEATURES[x] for x in train_families}
    val_features=FAMILY_FEATURES["source-C"]; test_features=FAMILY_FEATURES["source-D"]
    if val_features in train_features or test_features in train_features or val_features==test_features:
        raise AssertionError("held-out family feature pairing must be unseen")
    rule_solutions=recover_mod3_polynomial_rule(train)
    recovered_coefficients=rule_solutions[0] if len(rule_solutions)==1 else None
    rule_recovery_report={
        "hypothesis_class":"mod-3 polynomial over bias, a, b, c, a*b, a*c, b*c",
        "fit_split":"train_only",
        "solution_count":len(rule_solutions),
        "status":"unique_exact_fit" if len(rule_solutions)==1 else ("no_exact_fit" if not rule_solutions else "ambiguous_exact_fit"),
        "terms":list(MOD3_POLYNOMIAL_TERMS),
        "coefficients":list(recovered_coefficients) if recovered_coefficients is not None else None,
    }

    def native_rows(model,graph,rows):
        out=[]
        for family,seq,target in rows:
            query=NativeCompositionQuery(tuple(f"{family}-r{i}" for i in seq))
            pred=model.predict_query(graph,query)
            out.append((tuple(sorted(seq)),target,[pred["probabilities"][str(c)] for c in range(3)]))
        return out
    def grouped(rows):
        groups={}
        for triple,target,probs in rows:
            groups.setdefault("-".join(map(str,triple)),[]).append((target,probs))
        return {key:metrics(value) for key,value in sorted(groups.items())}
    runs=[]
    for seed in seeds:
        native_candidates=[]
        for lr in NATIVE_LR_CANDIDATES:
            model=NativeStructureEncoder.initialize(train_graph,dimension=16,max_order=3,seed=seed)
            losses=native_train(model,train_graph,train,max(1,min(20,epochs)),seed,lr=lr)
            score=metrics([(target,probs) for _triple,target,probs in native_rows(model,val_graph,val)])
            native_candidates.append({"lr":lr,"score":score,"losses":losses})
        best_native=min(native_candidates,key=lambda x:(-x["score"]["accuracy"],x["score"]["log_loss"]))
        native=NativeStructureEncoder.initialize(train_graph,dimension=16,max_order=3,seed=seed)
        native_losses=native_train(native,train_graph,train,epochs,seed,lr=best_native["lr"])
        native_val_rows=native_rows(native,val_graph,val)
        native_test_rows=native_rows(native,test_graph,test)

        mlp_candidates=[]
        for lr in MLP_LR_CANDIDATES:
            model=PositionMLP(seed)
            losses=model.fit(train,max(1,min(20,epochs)),seed,lr=lr)
            score=metrics([(target,model.predict_proba(seq,family)) for family,seq,target in val])
            mlp_candidates.append({"lr":lr,"score":score,"losses":losses})
        best_mlp=min(mlp_candidates,key=lambda x:(-x["score"]["accuracy"],x["score"]["log_loss"]))
        mlp=PositionMLP(seed)
        mlp_losses=mlp.fit(train,epochs,seed,lr=best_mlp["lr"])
        mlp_val_rows=[(tuple(sorted(seq)),target,mlp.predict_proba(seq,family)) for family,seq,target in val]
        mlp_test_rows=[(tuple(sorted(seq)),target,mlp.predict_proba(seq,family)) for family,seq,target in test]
        oracle_rows=[(tuple(sorted(seq)),target,[1. if c==target else 0. for c in range(3)]) for _f,seq,target in test]
        recovered_val_rows=mod3_rule_predictions(val,recovered_coefficients) if recovered_coefficients is not None else []
        recovered_test_rows=mod3_rule_predictions(test,recovered_coefficients) if recovered_coefficients is not None else []
        runs.append({
            "rule_recovery":rule_recovery_report,
            "seed":seed,
            "selection":{
                "native_learning_rate":best_native["lr"],
                "native_validation_candidates":[{"learning_rate":x["lr"],"metrics":x["score"]} for x in native_candidates],
                "mlp_learning_rate":best_mlp["lr"],
                "mlp_validation_candidates":[{"learning_rate":x["lr"],"metrics":x["score"]} for x in mlp_candidates],
                "selection_rule":"highest validation accuracy, then lowest validation log loss",
            },
            "training":{"examples":len(train),
                "native_initial_loss":native_losses[0],"native_final_loss":native_losses[-1],
                "mlp_initial_loss":mlp_losses[0],"mlp_final_loss":mlp_losses[-1]},
            "validation":{
                "native_classiang":metrics([(y,p) for _t,y,p in native_val_rows]),
                "ordinary_mlp":metrics([(y,mlp.predict_proba(s,family)) for family,s,y in val]),
                "train_only_mod3_polynomial_rule_recovery":metrics([(y,p) for _t,y,p in recovered_val_rows]) if recovered_val_rows else None,
            },
            "locked_test":{
                "native_classiang":metrics([(y,p) for _t,y,p in native_test_rows]),
                "ordinary_mlp":metrics([(y,p) for _t,y,p in mlp_test_rows]),
                "symbolic_rule_oracle":metrics([(y,p) for _t,y,p in oracle_rows]),
                "train_only_mod3_polynomial_rule_recovery":metrics([(y,p) for _t,y,p in recovered_test_rows]) if recovered_test_rows else None,
                "native_per_composition":grouped(native_test_rows),
                "mlp_per_composition":grouped(mlp_test_rows),
            },
        })
    def class_counts(rows):
        return {str(c):sum(1 for _f,_s,y in rows if y==c) for c in range(3)}
    return {
        "format":"zhouyi-ai.native-classiang-zero-shot-composition-benchmark","schema_version":3,
        "protocol":{
            "label_source":"explicit synthetic nonlinear order-sensitive rule","gold_data_used":False,
            "training_source_families":list(train_families),"validation_source_family":"source-C",
            "locked_test_source_family":"source-D",
            "training_family_feature_pairs":[list(x) for x in sorted(train_features)],
            "validation_family_feature_pair":list(val_features),
            "locked_test_family_feature_pair":list(test_features),
            "held_out_family_feature_pairs_unseen":True,
            "primitive_relation_vocabulary":[f"primitive-{i}" for i in PRIMITIVES],
            "legacy_v1_v2_held_out_compositions_excluded_from_v3":[list(x) for x in LEGACY_V1_V2_HELD_OUT_TRIPLES],
            "validation_held_out_compositions":[list(x) for x in VALIDATION_TRIPLES],
            "locked_test_held_out_compositions":[list(x) for x in LOCKED_TEST_TRIPLES],
            "training_triple_count":len(train_triples),
            "train_examples":len(train),"validation_examples":len(val),"locked_test_examples":len(test),
            "train_class_counts":class_counts(train),"validation_class_counts":class_counts(val),
            "locked_test_class_counts":class_counts(test),
            "test_labels_used_for_training_or_selection":False,
            "primitive_vocabulary_seen_during_training":True,
            "locked_test_compositions_seen_during_training":False,
            "all_primitive_pairs_seen_during_training":True,
            "source_family_overlap":False,
            "claim_boundary":"Controlled synthetic compositional transfer with held-out domain-attribute pairings; not ancient-text semantics or Gold-level cognition.",
        },
        "configuration":{"seeds":list(seeds),"epochs_per_final_fit":epochs,
            "native_learning_rate_candidates":list(NATIVE_LR_CANDIDATES),
            "mlp_learning_rate_candidates":list(MLP_LR_CANDIDATES),
            "selection_epochs_per_candidate":max(1,min(20,epochs))},
        "runs":runs,
    }


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",default="17,29,43"); parser.add_argument("--epochs",type=int,default=100)
    parser.add_argument("--output",default="native-zero-shot-composition-benchmark.json")
    args=parser.parse_args(); seeds=tuple(int(x) for x in args.seeds.split(",") if x.strip())
    report=run_benchmark(seeds, args.epochs)
    payload=json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True)
    Path(args.output).write_text(payload+"\n",encoding="utf-8"); print(payload)
if __name__=="__main__": main()
