"""Synthetic, source-family-disjoint compositional transfer benchmark.
This measures controlled mechanism learning, not ancient-text semantics or Gold cognition.
"""
import argparse, itertools, json, math, random
from pathlib import Path
from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_foundation import NativeStructureEncoder, NativeCompositionQuery

PRIMITIVES=tuple(range(8))
VALIDATION_TRIPLES=((0,1,2),(1,3,5),(2,4,6))
LOCKED_TEST_TRIPLES=((0,3,7),(1,4,7),(2,5,6),(3,4,5))
NATIVE_LR_CANDIDATES=(0.025,0.05,0.1,0.2)
MLP_LR_CANDIDATES=(0.02,0.035,0.05)

def label(seq):
    a,b,c=seq
    return ((a+1)*(b+2)+2*(c+1)+a*c)%3

def family_graph(family):
    evidence=tuple(EvidenceRef(f"{family}-e{i}",f"source-{family}",family,
        f"synthetic-record-{i}","CC0-1.0",True) for i in PRIMITIVES)
    symbols=tuple(Symbol(f"{family}-s{i}","synthetic-domain","primitive-node",
        (("kind","shared-node"),),(f"{family}-e{i}",)) for i in PRIMITIVES)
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
    """Ordinary one-hidden-layer neural baseline over position-wise one-hot inputs."""
    def __init__(self,seed,hidden=None):
        rng=random.Random(seed); self.input_dim=3*len(PRIMITIVES)
        self.hidden=hidden or max(32,4*len(PRIMITIVES))
        self.w1=[[rng.uniform(-.15,.15) for _ in range(self.input_dim)] for _ in range(self.hidden)]
        self.b1=[0.]*self.hidden
        self.w2=[[rng.uniform(-.15,.15) for _ in range(self.hidden)] for _ in range(3)]
        self.b2=[0.]*3
    @staticmethod
    def encode(seq):
        width=len(PRIMITIVES); x=[0.]*(3*width)
        for p,r in enumerate(seq): x[p*width+r]=1.
        return x
    def forward(self,seq):
        x=self.encode(seq)
        h=[math.tanh(self.b1[i]+sum(w*v for w,v in zip(self.w1[i],x))) for i in range(self.hidden)]
        return x,h,softmax([self.b2[c]+sum(w*v for w,v in zip(self.w2[c],h)) for c in range(3)])
    def predict_proba(self,seq): return self.forward(seq)[2]
    def fit(self,rows,epochs,seed,lr=.035,l2=1e-5):
        rng=random.Random(seed); losses=[]
        for _ in range(epochs):
            order=list(range(len(rows))); rng.shuffle(order); total=0.
            for ix in order:
                _family,seq,target=rows[ix]; x,h,p=self.forward(seq)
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

def run_benchmark(seeds=(17,29,43),epochs=100):
    if not seeds or epochs<1: raise ValueError("seeds and positive epochs are required")
    all_sequences=tuple(itertools.permutations(PRIMITIVES,3))
    val_sets={tuple(sorted(x)) for x in VALIDATION_TRIPLES}
    test_sets={tuple(sorted(x)) for x in LOCKED_TEST_TRIPLES}
    if val_sets & test_sets: raise AssertionError("validation/test composition overlap")
    train_seq=tuple(x for x in all_sequences if tuple(sorted(x)) not in val_sets|test_sets)
    val_seq=tuple(x for triple in VALIDATION_TRIPLES for x in itertools.permutations(triple,3))
    test_seq=tuple(x for triple in LOCKED_TEST_TRIPLES for x in itertools.permutations(triple,3))
    train_families=("source-A","source-B")
    train_graph=merge_graphs(tuple(family_graph(x) for x in train_families))
    val_graph=family_graph("source-C"); test_graph=family_graph("source-D")
    train=tuple(x for family in train_families for x in examples(family,train_seq))
    val=examples("source-C",val_seq); test=examples("source-D",test_seq)
    train_combos={tuple(sorted(x[1])) for x in train}
    if train_combos & {tuple(sorted(x[1])) for x in val+test}: raise AssertionError("held-out composition leaked")
    if {x[0] for x in train} & {x[0] for x in test}: raise AssertionError("test family leaked")
    seen_pairs={tuple(sorted(pair)) for _f,seq,_y in train for pair in itertools.combinations(seq,2)}
    if seen_pairs!={tuple(x) for x in itertools.combinations(PRIMITIVES,2)}: raise AssertionError("primitive-pair coverage incomplete")
    if len(train_graph.relations)!=2*len(PRIMITIVES): raise AssertionError("training graph contains non-training-family relations")
    def native_eval(model,graph,rows):
        out=[]
        for family,seq,target in rows:
            query=NativeCompositionQuery(tuple(f"{family}-r{i}" for i in seq))
            pred=model.predict_query(graph,query)
            out.append((target,[pred["probabilities"][str(c)] for c in range(3)]))
        return metrics(out)
    runs=[]
    for seed in seeds:
        native_candidates=[]
        for lr in NATIVE_LR_CANDIDATES:
            model=NativeStructureEncoder.initialize(train_graph,dimension=16,max_order=3,seed=seed)
            losses=native_train(model,train_graph,train,max(1,min(20,epochs)),seed,lr=lr)
            score=native_eval(model,val_graph,val)
            native_candidates.append({"lr":lr,"score":score,"losses":losses})
        best_native=min(native_candidates,key=lambda x:(-x["score"]["accuracy"],x["score"]["log_loss"]))
        native=NativeStructureEncoder.initialize(train_graph,dimension=16,max_order=3,seed=seed)
        native_losses=native_train(native,train_graph,train,epochs,seed,lr=best_native["lr"])
        native_val=native_eval(native,val_graph,val)
        native_test=native_eval(native,test_graph,test)

        mlp_candidates=[]
        for lr in MLP_LR_CANDIDATES:
            model=PositionMLP(seed)
            losses=model.fit(train,max(1,min(20,epochs)),seed,lr=lr)
            score=metrics([(target,model.predict_proba(seq)) for _f,seq,target in val])
            mlp_candidates.append({"lr":lr,"score":score,"losses":losses})
        best_mlp=min(mlp_candidates,key=lambda x:(-x["score"]["accuracy"],x["score"]["log_loss"]))
        mlp=PositionMLP(seed)
        mlp_losses=mlp.fit(train,epochs,seed,lr=best_mlp["lr"])
        mlp_val=metrics([(target,mlp.predict_proba(seq)) for _f,seq,target in val])
        mlp_test=metrics([(target,mlp.predict_proba(seq)) for _f,seq,target in test])
        oracle=metrics([(target,[1. if c==target else 0. for c in range(3)]) for _f,_seq,target in test])
        runs.append({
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
            "validation":{"native_classiang":native_val,"ordinary_mlp":mlp_val},
            "locked_test":{"native_classiang":native_test,"ordinary_mlp":mlp_test,"symbolic_rule_oracle":oracle},
        })
    return {
        "format":"zhouyi-ai.native-classiang-zero-shot-composition-benchmark","schema_version":2,
        "protocol":{
            "label_source":"explicit synthetic nonlinear order-sensitive rule","gold_data_used":False,
            "training_source_families":list(train_families),"validation_source_family":"source-C",
            "locked_test_source_family":"source-D",
            "primitive_relation_vocabulary":[f"primitive-{i}" for i in PRIMITIVES],
            "validation_held_out_compositions":[list(x) for x in VALIDATION_TRIPLES],
            "locked_test_held_out_compositions":[list(x) for x in LOCKED_TEST_TRIPLES],
            "train_examples":len(train),"validation_examples":len(val),"locked_test_examples":len(test),
            "test_labels_used_for_training_or_selection":False,"primitive_vocabulary_seen_during_training":True,
            "locked_test_compositions_seen_during_training":False,"all_primitive_pairs_seen_during_training":True,
            "source_family_overlap":False,
            "claim_boundary":"Controlled synthetic compositional transfer only; not ancient-text semantics or Gold-level cognition.",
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
