"""Build the portable Kaggle notebook, project bundle, and audit/readiness docs."""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Dual_Aspect_Graph_JEPA_Kaggle.ipynb"
BUNDLE = ROOT / "dual_aspect_graph_jepa_kaggle_bundle.zip"


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


cells = [
md(r"""
# Dual-Aspect Graph-JEPA: Kaggle experiment notebook

This notebook runs the current project code on its synthetic cybersecurity behavior dataset. The **medium** preset is the default; small is a quick smoke run and large is optional. The test split is held out from JEPA fitting and downstream model fitting. Results are research prototypes, not security performance claims.

**Start here:** upload this notebook and `dual_aspect_graph_jepa_kaggle_bundle.zip` as a Kaggle Dataset, attach that dataset using **Add Input**, then choose GPU in Notebook options if available and select **Run All**. GPU execution is optional; small scale works as a CPU smoke test.
"""),
md("## 1. Environment and hardware\n\nShow the runtime and select CUDA when Kaggle provides it. The cell leaves Kaggle's installed PyTorch untouched."),
code(r"""
import os, sys, platform, importlib.util, subprocess, json, random, time, zipfile, shutil, glob
from pathlib import Path
import numpy as np
import torch

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Python:', platform.python_version())
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('Selected device:', DEVICE)
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    props = torch.cuda.get_device_properties(0)
    print(f'GPU memory: {props.total_memory / 1024**3:.2f} GiB')

missing = [name for name in ('torch_geometric', 'pandas', 'networkx', 'matplotlib', 'tqdm') if importlib.util.find_spec(name) is None]
if missing:
    packages = {'torch_geometric':'torch-geometric'}
    install = [packages.get(x, x) for x in missing]
    print('Installing missing packages only:', install)
    proc = subprocess.run([sys.executable, '-m', 'pip', 'install', *install], text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError('Dependency installation failed. Kaggle needs internet enabled or a runtime image with these packages.\n' + proc.stderr[-4000:])
    print(proc.stdout[-1500:])
"""),
md("## 2. Project setup\n\nFind and extract the uploaded bundle from Kaggle inputs. No local paths or credentials are used."),
code(r"""
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
WORK = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd() / 'kaggle_working'
WORK.mkdir(parents=True, exist_ok=True)
RESULTS_ROOT = WORK / 'dual_aspect_graph_jepa_results'
RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
INPUT_ROOT = Path('/kaggle/input')
bundle_candidates = list(INPUT_ROOT.glob('**/dual_aspect_graph_jepa_kaggle_bundle.zip')) if INPUT_ROOT.exists() else []
if not bundle_candidates:
    bundle_candidates = list(Path.cwd().glob('dual_aspect_graph_jepa_kaggle_bundle.zip'))
PROJECT = WORK / 'dual_aspect_graph_jepa_project'
if bundle_candidates:
    PROJECT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_candidates[0]) as zf: zf.extractall(PROJECT)
    if not (PROJECT / 'src').exists():
        roots = [p for p in PROJECT.iterdir() if p.is_dir() and (p / 'src').exists()]
        if roots: PROJECT = roots[0]
    source_label = str(bundle_candidates[0])
else:
    # Kaggle datasets may contain the bundle's extracted files instead of the ZIP itself.
    markers = list(INPUT_ROOT.glob('**/src/models/jepa_objective.py')) if INPUT_ROOT.exists() else []
    if not markers: raise FileNotFoundError('Project files not found. Attach the uploaded bundle dataset with Add Input.')
    source_root = markers[0].parents[2]
    if PROJECT.exists(): shutil.rmtree(PROJECT)
    shutil.copytree(source_root, PROJECT)
    source_label = f'extracted dataset folder: {source_root}'
sys.path.insert(0, str(PROJECT))
required = ['src/models/jepa_objective.py','src/training/trainer.py','scripts/generate_expanded_dataset.py']
missing_files = [f for f in required if not (PROJECT / f).is_file()]
if missing_files: raise FileNotFoundError(f'Bundle missing required project files: {missing_files}')
print(json.dumps({'project_root':str(PROJECT),'source':source_label,'seed':SEED,'results_root':str(RESULTS_ROOT),'setup':'ok'}, indent=2))
"""),
md("## 3. Dataset preparation and audit\n\nChoose `small`, `medium`, or `large`. The default medium set contains 15 independent runs: nine train, three validation, and three test runs. If the bundled preset is missing, the project's generator creates it. The test split is reserved for final evaluation."),
code(r"""
SCALE = 'medium'  # Change to 'small' for a fast CPU smoke run; 'large' is optional.
DATA_ROOT = PROJECT / 'data' / 'expanded_v12'
dataset_dir = DATA_ROOT / SCALE
if not dataset_dir.exists() or not list((dataset_dir / 'train').glob('*.csv')):
    print(f'{SCALE} data not bundled; generating with the existing project generator.')
    subprocess.run([sys.executable, str(PROJECT/'scripts/generate_expanded_dataset.py'), '--scale', SCALE, '--output-dir', str(DATA_ROOT)], cwd=PROJECT, check=True)
manifest_path = dataset_dir / 'manifest.json'
audit_path = dataset_dir / 'audit_report.json'
if not manifest_path.exists(): raise FileNotFoundError(f'Missing manifest: {manifest_path}')
manifest = json.loads(manifest_path.read_text())
audit = json.loads(audit_path.read_text()) if audit_path.exists() else {'audit_report_missing':True}
split_files = {s: sorted((dataset_dir/s).glob('*.csv')) for s in ('train','val','test')}
if any(not p for p in split_files.values()): raise RuntimeError(f'One or more data splits are empty: { {k:len(v) for k,v in split_files.items()} }')
run_names = {s:{p.stem for p in ps} for s,ps in split_files.items()}
assert not (run_names['train'] & run_names['val'] or run_names['train'] & run_names['test'] or run_names['val'] & run_names['test']), 'Run leakage across splits.'
print('Preset sizes (generator config): small 6 runs, medium 15, large 30.')
print('Observed runs:', {k:len(v) for k,v in split_files.items()})
print('Auditor summary:', json.dumps({k:audit.get(k) for k in ('leakage_free','total_events','total_windows','duplicate_event_rows','schema_errors') if k in audit}, indent=2))
print('Manifest:', json.dumps(manifest, indent=2)[:3000])
"""),
md("## 4. Graph construction and checks\n\nThe existing project converter builds PyTorch Geometric heterogeneous graphs. Identity one-hot input columns are masked before any model sees them. Relation metadata is derived from **training runs only**; validation and test graphs are aligned to it, and unseen relation triplets are reported."),
code(r"""
from scripts.train_jepa import load_graphs
from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES
train_graphs, edge_types, train_targets = load_graphs(split_files['train'])
val_graphs, _, _ = load_graphs(split_files['val'])
test_graphs, _, test_targets = load_graphs(split_files['test'])
train_relations = set(edge_types)
unseen = {'val':0,'test':0}
for split_name, graphs in [('val',val_graphs),('test',test_graphs)]:
    for graph in graphs:
        unseen[split_name] += len(set(graph.edge_types)-train_relations)
        for edge in list(graph.edge_types):
            if edge not in train_relations: del graph[edge]
        for edge in edge_types:
            if edge not in graph.edge_types: graph[edge].edge_index = torch.empty((2,0),dtype=torch.long)
for graph in train_graphs:
    for edge in edge_types:
        if edge not in graph.edge_types: graph[edge].edge_index = torch.empty((2,0),dtype=torch.long)
print('Node types:', CANONICAL_ENTITY_TYPES)
print('Train-derived relation triplets:', len(edge_types), 'unseen triplets dropped in val/test:', unseen)
print('Per-split graphs:', {k:len(v) for k,v in [('train',train_graphs),('val',val_graphs),('test',test_graphs)]})
for name, graph in [('train',train_graphs[0]),('val',val_graphs[0]),('test',test_graphs[0])]:
    print(name, 'nodes:', {nt:int(graph[nt].num_nodes) for nt in graph.node_types}, 'edges:', sum(int(graph[e].edge_index.shape[1]) for e in graph.edge_types))
    dims = {nt:int(graph[nt].x.shape[-1]) for nt in graph.node_types}
    assert set(graph.node_types)==set(CANONICAL_ENTITY_TYPES) and set(dims.values())=={39}, dims
    assert all(torch.isfinite(graph[nt].x).all() for nt in graph.node_types)
print('Input features: 39 per node type. Labels stored separately. Current edge_attr dimension: 45; HGT uses relation topology, not edge_attr.')
"""),
md("## 5. Model initialization\n\nThis uses the current eight-node-type HGT encoders, frozen EMA target branch, type-aware latent aggregation, two-layer predictor, and masked Smooth L1 loss. These are the repository defaults used in its training CLI."),
code(r"""
from src.models import ContextTargetEncoderPair, GraphJEPAModule, HeteroEncoderConfig, JEPAPredictorConfig
from src.models.latent_aggregator import TypeAwareLatentAggregator
from src.training import GraphJEPATrainer, TrainingConfig
from src.sampling import SamplingConfig
encoder_config = HeteroEncoderConfig(input_dim=39, hidden_dim=32, num_layers=2, num_heads=2, dropout=0.1)
metadata = (list(CANONICAL_ENTITY_TYPES), edge_types)
pair = ContextTargetEncoderPair(metadata=metadata, config=encoder_config)
latent_dim = len(CANONICAL_ENTITY_TYPES)*encoder_config.hidden_dim + len(CANONICAL_ENTITY_TYPES)
predictor_config = JEPAPredictorConfig(latent_dim=latent_dim, hidden_dim=128, num_layers=2, dropout=0.1)
model = GraphJEPAModule(pair, predictor_config)
def pcount(module): return sum(p.numel() for p in module.parameters())
print('Online encoder parameters:', pcount(pair.context_encoder))
print('Target encoder parameters:', pcount(pair.target_encoder), '(frozen; EMA tau =', encoder_config.ema_tau, ')')
print('Predictor parameters:', pcount(model.predictor), 'latent dimension:', latent_dim)
print('Total parameters:', pcount(model), 'trainable:', sum(p.numel() for p in model.parameters() if p.requires_grad))
print('Loss: masked Smooth L1; target branch stop-gradient is enforced by project code.')
"""),
md("## 6. Checkpoint discovery and compatibility\n\nThe notebook searches Kaggle inputs and working storage. Checkpoints without architecture metadata are preserved but treated as unverifiable. Loading also requires exact state-dictionary keys and tensor shapes. New run output uses a unique directory so prior checkpoints are never overwritten."),
code(r"""
checkpoint_paths = []
for base in [Path('/kaggle/input'), Path('/kaggle/working'), PROJECT/'outputs']:
    if base.exists(): checkpoint_paths.extend(base.rglob('*.pt'))
checkpoint_paths = sorted(set(checkpoint_paths))
print('Checkpoint candidates found:', len(checkpoint_paths))
for p in checkpoint_paths[:30]: print(' -', p)
def check_state(target, incoming):
    return set(target)==set(incoming) and all(target[k].shape==incoming[k].shape for k in target)
def inspect_checkpoint(path):
    try:
        payload=torch.load(path,map_location='cpu',weights_only=False)
        meta=payload.get('model_metadata')
        if not meta: return False, f"legacy payload, no model_metadata (epoch {payload.get('epoch','?')})"
        expected={'node_types':list(CANONICAL_ENTITY_TYPES),'edge_types':[list(x) for x in edge_types], 'encoder_config':encoder_config.__dict__, 'predictor_config':predictor_config.__dict__}
        for key,val in expected.items():
            if meta.get(key)!=val: return False, f'metadata mismatch: {key}'
        pairs=[('online_encoder_state_dict',pair.context_encoder.state_dict()),('target_encoder_state_dict',pair.target_encoder.state_dict()),('predictor_state_dict',model.predictor.state_dict())]
        for key,current in pairs:
            if key not in payload or not check_state(current,payload[key]): return False,f'{key} keys/shapes mismatch'
        return True, f"compatible epoch {payload.get('epoch','?')}"
    except Exception as exc: return False,f'cannot inspect: {type(exc).__name__}: {exc}'
compatible=[]
for p in checkpoint_paths:
    ok,why=inspect_checkpoint(p)
    print(('COMPATIBLE' if ok else 'SKIP'),p,why)
    if ok: compatible.append(p)
RESUME_PATH = None  # Optionally set to a printed compatible checkpoint path.
if RESUME_PATH:
    ok,why=inspect_checkpoint(Path(RESUME_PATH))
    if not ok: raise ValueError(f'Refusing incompatible checkpoint: {why}')
    print('Resume selected:',RESUME_PATH)
else:
    print('No checkpoint selected. If only legacy checkpoints exist, the notebook preserves them and starts fresh.')
"""),
md("## 7. JEPA training\n\nDefaults are intentionally modest for Kaggle: medium data, 10 epochs, eight sampled patches per epoch. The project trainer handles context/target sampling, optimizer, EMA updates, validation, and versioned per-epoch checkpoints. It has no LR scheduler or early stopping; this notebook reports that plainly. A resume path is supported above when metadata matches."),
code(r"""
RUN_ID = time.strftime('%Y%m%d_%H%M%S') + '_' + str(os.getpid())
RUN_DIR = RESULTS_ROOT / RUN_ID
CKPT_DIR = RUN_DIR / 'checkpoints'; LOG_DIR = RUN_DIR / 'logs'
CKPT_DIR.mkdir(parents=True,exist_ok=False); LOG_DIR.mkdir(parents=True,exist_ok=True)
EPOCHS = 10
SAMPLES_PER_EPOCH = 8
training_config=TrainingConfig(epochs=EPOCHS,samples_per_epoch=SAMPLES_PER_EPOCH,device=str(DEVICE),seed=SEED,checkpoint_dir=str(CKPT_DIR),log_dir=str(LOG_DIR),save_every_epochs=1,log_to_console=True)
trainer=GraphJEPATrainer(model,training_config,sampling_config=SamplingConfig(strategy='att_lpa',seed=SEED))
history=trainer.fit(train_graphs,val_graphs,resume_from=RESUME_PATH)
history_rows=[m.__dict__ for m in history]
(RUN_DIR/'training_history.json').write_text(json.dumps(history_rows,indent=2,default=str))
best_row=min((r for r in history_rows if r.get('val_loss') is not None),key=lambda x:x['val_loss'],default=None)
if best_row:
    best_source=CKPT_DIR/f"checkpoint_epoch_{int(best_row['epoch']):04d}.pt"
    best_path=CKPT_DIR/f"best_checkpoint_epoch_{int(best_row['epoch']):04d}.pt"
    shutil.copy2(best_source,best_path)
else:
    best_path=sorted(CKPT_DIR.glob('checkpoint_epoch_*.pt'))[-1]
from src.training.checkpoint_manager import CheckpointManager
CheckpointManager.load_checkpoint(best_path, model, optimizer=None, map_location=DEVICE)
print('Loaded best validation checkpoint for downstream evaluation:', best_path.name)
print('Best validation row:',best_row)
print('Run directory:',RUN_DIR)
if torch.cuda.is_available(): print('Peak GPU memory allocated GiB:',torch.cuda.max_memory_allocated()/1024**3)
"""),
md("## 8. Phase 5: held-out identity and threat evaluation\n\nTrain probes and simple baselines on frozen embeddings from train runs; select logistic-regression regularization on validation runs; evaluate once on held-out test runs. Identity labels are omitted where unknown. Majority-class and logistic-regression baselines make probe quality easier to interpret."),
code(r"""
from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES

def collect_latents(graphs, targets):
    model.eval(); xs=[]; yt=[]; yi=[]
    with torch.no_grad():
        for graph,targ in zip(graphs,targets):
            emb=model.encoder_pair.encode_context(graph.clone().to(DEVICE))
            for nt in CANONICAL_ENTITY_TYPES:
                n=emb[nt].shape[0]
                if n:
                    xs.append(emb[nt].detach().cpu().numpy())
                    yt.extend(targ[nt]['threat'].cpu().numpy().tolist())
                    yi.extend(targ[nt]['identity'].cpu().numpy().tolist())
    return np.concatenate(xs),np.asarray(yt,dtype=int),np.asarray(yi,dtype=int)
Xtr,ytr,itr=collect_latents(train_graphs,train_targets)
Xva,yva,iva=collect_latents(val_graphs,[_ for _ in []]) if False else (None,None,None)
# Re-load labels for validation runs (same converter; no labels used in JEPA fitting).
_,_,val_targets=load_graphs(split_files['val'])
Xva,yva,iva=collect_latents(val_graphs,val_targets)
Xte,yte,ite=collect_latents(test_graphs,test_targets)
def metric_summary(y,pred,classes):
    cm=np.zeros((len(classes),len(classes)),dtype=int)
    for a,b in zip(y,pred):
        if a in classes and b in classes: cm[classes.index(a),classes.index(b)]+=1
    per={}; precisions=[];recalls=[];f1s=[]
    for i,c in enumerate(classes):
        tp=cm[i,i]; fp=cm[:,i].sum()-tp; fn=cm[i,:].sum()-tp
        p=tp/(tp+fp) if tp+fp else 0.; r=tp/(tp+fn) if tp+fn else 0.; f=2*p*r/(p+r) if p+r else 0.
        per[str(c)]={'precision':p,'recall':r,'f1-score':f,'support':int(cm[i,:].sum())};precisions.append(p);recalls.append(r);f1s.append(f)
    return {'accuracy':float(np.mean(np.asarray(y)==np.asarray(pred))) if len(y) else 0.,'macro_precision':float(np.mean(precisions)),'macro_recall':float(np.mean(recalls)),'macro_f1':float(np.mean(f1s)),'balanced_accuracy':float(np.mean(recalls)),'confusion_matrix':cm.tolist(),'per_class':per}
def curve_points(y,scores,positive):
    order=np.argsort(-np.asarray(scores)); yy=(np.asarray(y)[order]==positive).astype(int); ss=np.asarray(scores)[order]
    tp=np.cumsum(yy); fp=np.cumsum(1-yy); P=max(1,int(yy.sum())); N=max(1,int((1-yy).sum()))
    tpr=np.r_[0,tp/P]; fpr=np.r_[0,fp/N]; roc_auc=float(np.sum((tpr[1:]+tpr[:-1])*np.diff(fpr)/2))
    precision=tp/np.maximum(tp+fp,1); recall=tp/P
    ap=float(np.sum((recall-np.r_[0,recall[:-1]])*precision))
    return [[float(a),float(b)] for a,b in zip(fpr,tpr)], [[float(a),float(b)] for a,b in zip(recall,precision)], roc_auc, ap
def fit_eval(Xtr,ytr,Xva,yva,Xte,yte,classes,task):
    valid_tr=ytr>=0; valid_va=yva>=0; valid_te=yte>=0
    Xtr,ytr=Xtr[valid_tr],ytr[valid_tr]; Xva,yva=Xva[valid_va],yva[valid_va]; Xte,yte=Xte[valid_te],yte[valid_te]
    if len(set(ytr))<2: raise ValueError(f'{task}: training labels have fewer than two classes')
    def fit_linear(weight_decay):
        torch.manual_seed(SEED)
        net=torch.nn.Linear(Xtr.shape[1],len(classes)).to(DEVICE)
        x=torch.tensor(Xtr,dtype=torch.float32,device=DEVICE); y=torch.tensor(ytr,dtype=torch.long,device=DEVICE)
        counts=torch.bincount(y,minlength=len(classes)).float(); weights=counts.sum()/(len(classes)*counts.clamp_min(1))
        opt=torch.optim.AdamW(net.parameters(),lr=.03,weight_decay=weight_decay)
        for _ in range(150):
            opt.zero_grad(set_to_none=True); loss=torch.nn.functional.cross_entropy(net(x),y,weight=weights);loss.backward();opt.step()
        return net
    def predict(net,x):
        with torch.no_grad(): return net(torch.tensor(x,dtype=torch.float32,device=DEVICE)).softmax(-1).cpu().numpy()
    # Validation-only choice among a small, fixed L2 regularization grid.
    choices=[]
    for wd in (.0001,.001,.01,.1):
        net=fit_linear(wd); pv=predict(net,Xva); score=metric_summary(yva,pv.argmax(-1),classes)['macro_f1']; choices.append((score,wd))
    best_wd=max(choices)[1]; net=fit_linear(best_wd); probs=predict(net,Xte); pred=probs.argmax(-1)
    majority=max(classes,key=lambda c:int((ytr==c).sum())); dummy_pred=np.full(len(yte),majority)
    result={'task':task,'train_n':int(len(ytr)),'validation_n':int(len(yva)),'test_n':int(len(yte)),'selected_weight_decay_on_validation':best_wd,'validation_macro_f1_by_weight_decay':{str(c):float(s) for s,c in choices},'classes':list(classes),**metric_summary(yte,pred,classes),'majority_baseline_accuracy':float(np.mean(yte==dummy_pred)),'majority_baseline_macro_f1':metric_summary(yte,dummy_pred,classes)['macro_f1'],'predictions':pred.tolist(),'probabilities':probs.tolist(),'test_labels':yte.tolist()}
    if len(set(yte))==2:
        roc,pr,roc_auc,ap=curve_points(yte,probs[:,classes.index(classes[-1])],classes[-1]);result['roc_curve']=roc;result['pr_curve']=pr
        result['roc_auc']=float(roc_auc);result['pr_auc_average_precision']=float(ap)
    else: result['roc_auc']=None; result['pr_auc_average_precision']=None
    return result,net
threat_metrics,threat_model=fit_eval(Xtr,ytr,Xva,yva,Xte,yte,(0,1),'threat')
identity_metrics,identity_model=fit_eval(Xtr,itr,Xva,iva,Xte,ite,(0,1,2),'identity')
from src.models import BehavioralThreatHead, BehavioralIdentityHead, BehavioralIdentityAssuranceEngine
def fit_project_heads():
    torch.manual_seed(SEED)
    xt=torch.tensor(Xtr,dtype=torch.float32,device=DEVICE); xv=torch.tensor(Xva,dtype=torch.float32,device=DEVICE); xe=torch.tensor(Xte,dtype=torch.float32,device=DEVICE)
    yt=torch.tensor(ytr,dtype=torch.long,device=DEVICE); yv=torch.tensor(yva,dtype=torch.long,device=DEVICE); ye=torch.tensor(yte,dtype=torch.long,device=DEVICE)
    it=torch.tensor(itr,dtype=torch.long,device=DEVICE); iv=torch.tensor(iva,dtype=torch.long,device=DEVICE); ie=torch.tensor(ite,dtype=torch.long,device=DEVICE)
    th=BehavioralThreatHead(xt.shape[1]).to(DEVICE); ih=BehavioralIdentityHead(xt.shape[1]).to(DEVICE)
    opt=torch.optim.AdamW(list(th.parameters())+list(ih.parameters()),lr=1e-2,weight_decay=1e-3)
    pos=torch.bincount(yt,minlength=2).float(); pos_weight=(pos[0]/pos[1].clamp_min(1)).view(1)
    im=it>=0; ic=torch.bincount(it[im],minlength=3).float(); iw=ic.sum()/(3*ic.clamp_min(1))
    best=None; best_state=None
    for epoch in range(100):
        th.train();ih.train();opt.zero_grad(set_to_none=True)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(th(xt),yt.float(),pos_weight=pos_weight)+torch.nn.functional.cross_entropy(ih(xt[im]),it[im],weight=iw)
        loss.backward();opt.step()
        th.eval();ih.eval()
        with torch.no_grad():
            vmask=iv>=0
            vp=ih(xv[vmask]).argmax(-1).cpu().numpy(); vl=iv[vmask].cpu().numpy()
            score=metric_summary(vl,vp,(0,1,2))['macro_f1']
        if best is None or score>best:
            best=score;best_state=({'threat':{k:v.detach().cpu().clone() for k,v in th.state_dict().items()},'identity':{k:v.detach().cpu().clone() for k,v in ih.state_dict().items()}})
    th.load_state_dict(best_state['threat']);ih.load_state_dict(best_state['identity']);th.eval();ih.eval()
    with torch.no_grad():
        tp=th(xe).sigmoid().cpu().numpy();t_pred=(tp>=.5).astype(int);ip=ih(xe[ie>=0]).softmax(-1).cpu().numpy();i_pred=ip.argmax(-1);il=ie[ie>=0].cpu().numpy()
    def summarize(y,pred,classes):
        return metric_summary(y,pred,classes)
    tr=summarize(yte,t_pred,(0,1)); ir=summarize(il,i_pred,(0,1,2))
    if len(set(yte))==2:
        roc,pr,roc_auc,ap=curve_points(yte,tp,1);tr['roc_curve']=roc;tr['pr_curve']=pr;tr['roc_auc']=roc_auc;tr['pr_auc_average_precision']=ap
    else: tr['roc_auc']=None;tr['pr_auc_average_precision']=None
    assurance=BehavioralIdentityAssuranceEngine(ih,th)
    with torch.no_grad(): ias=assurance(xe[ie>=0],ie[ie>=0]).mean().item()
    ir['mean_identity_assurance_score']=float(ias)
    return {'threat_project_head':tr,'identity_project_head':ir,'project_heads_selected_by':'validation identity macro-F1; 100 fixed epochs'},th,ih
project_head_metrics,project_threat_head,project_identity_head=fit_project_heads()
metrics={'threat':threat_metrics,'identity':identity_metrics,'project_neural_heads':project_head_metrics,'data_scale':SCALE,'test_split_used_only_for_final_evaluation':True,'note':'Synthetic simulation; exploratory, not an external benchmark.'}
(RUN_DIR/'evaluation_metrics.json').write_text(json.dumps(metrics,indent=2))
print('Threat held-out linear probe:',{k:v for k,v in threat_metrics.items() if k not in ('per_class','predictions','probabilities','test_labels','roc_curve','pr_curve')})
print('Identity held-out linear probe:',{k:v for k,v in identity_metrics.items() if k not in ('per_class','predictions','probabilities','test_labels','roc_curve','pr_curve')})
print('Project neural head metrics:',json.dumps(project_head_metrics,indent=2))
"""),
md("## 9. Plots and diagnostics\n\nAccuracy is the fraction correct; macro precision/recall/F1 give each class equal weight; balanced accuracy averages class recall. ROC-AUC measures ranking across thresholds and is shown only for two-class held-out labels. PR-AUC here is average precision. Confusion matrices show true versus predicted class counts."),
code(r"""
import matplotlib.pyplot as plt
plot_dir=RUN_DIR/'plots'; plot_dir.mkdir(exist_ok=True)
fig,ax=plt.subplots(figsize=(7,4))
ax.plot([r['epoch'] for r in history_rows],[r.get('train_loss') for r in history_rows],marker='o',label='Train')
ax.plot([r['epoch'] for r in history_rows],[r.get('val_loss') for r in history_rows],marker='o',label='Validation')
ax.set(xlabel='Epoch',ylabel='JEPA Smooth L1 loss',title='JEPA training history');ax.grid(alpha=.3);ax.legend();fig.tight_layout();fig.savefig(plot_dir/'jepa_loss.png',dpi=150);plt.show()
for task,res in [('threat',threat_metrics),('identity',identity_metrics)]:
    fig,ax=plt.subplots(figsize=(5,4)); cm=np.array(res['confusion_matrix']); im=ax.imshow(cm,cmap='Blues'); ax.set_xticks(range(len(res['classes']),),labels=res['classes']);ax.set_yticks(range(len(res['classes'])),labels=res['classes']);ax.set(xlabel='Predicted',ylabel='True',title=f'{task.title()} held-out confusion matrix');fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(plot_dir/f'{task}_confusion_matrix.png',dpi=150);plt.show()
    fig,ax=plt.subplots(figsize=(5,4)); labels=np.array(res['test_labels']); probs=np.array(res['probabilities'])
    if len(set(labels))==2:
        roc=np.array(res['roc_curve']); ax.plot(roc[:,0],roc[:,1],label=f"ROC AUC {res['roc_auc']:.3f}");ax.plot([0,1],[0,1],'--',color='gray');ax.set(xlabel='False positive rate',ylabel='True positive rate',title=f'{task.title()} ROC');ax.legend();fig.tight_layout();fig.savefig(plot_dir/f'{task}_roc.png',dpi=150);plt.show()
        pr=np.array(res['pr_curve']);fig,ax=plt.subplots(figsize=(5,4));ax.plot(pr[:,0],pr[:,1],label=f"AP {res['pr_auc_average_precision']:.3f}");ax.set(xlabel='Recall',ylabel='Precision',title=f'{task.title()} precision-recall');ax.legend();fig.tight_layout();fig.savefig(plot_dir/f'{task}_pr.png',dpi=150);plt.show()
fig,axes=plt.subplots(1,2,figsize=(9,3.5))
for ax,labels,title,classes in [(axes[0],ytr,'Train threat',('normal','suspicious')),(axes[1],itr[itr>=0],'Train identity',('Human','Machine','Hybrid'))]:
    counts=[int(np.sum(labels==i)) for i in range(len(classes))];ax.bar(classes,counts,color='steelblue');ax.set(title=title,ylabel='Node count');ax.tick_params(axis='x',rotation=15)
fig.tight_layout();fig.savefig(plot_dir/'training_class_distributions.png',dpi=150);plt.show()
"""),
md("## 10. Optional privacy and governance demonstrations\n\nEach block is isolated so optional tooling does not interrupt the core training/evaluation flow. DP here is a limited release for synthetic category counts. Groth16 uses the local demo setup and is not production-secure; Nova and formal theorem proving are not implemented."),
code(r"""
try:
    sample_csv=split_files['train'][0]
    proc=subprocess.run([sys.executable,str(PROJECT/'scripts/export_private_audit.py'),str(sample_csv),'--epsilon','1.0','--epsilon-budget','4.0','--output',str(RUN_DIR/'private_audit.json')],cwd=PROJECT,text=True,capture_output=True)
    print('DP audit exit:',proc.returncode,proc.stdout[-1200:],proc.stderr[-1200:])
except Exception as exc: print('Optional DP audit unavailable:',repr(exc))
try:
    proc=subprocess.run([sys.executable,str(PROJECT/'scripts/verify_ro_tdm.py'),'--output',str(RUN_DIR/'ro_tdm_verification.json')],cwd=PROJECT,text=True,capture_output=True)
    print('RO-TDM checker exit:',proc.returncode,proc.stdout[-1000:],proc.stderr[-1000:])
except Exception as exc: print('Optional RO-TDM checker unavailable:',repr(exc))
try:
    RUN_ZKP_DEMO = False  # Set True to install its Node dependencies and run the optional demo.
    if RUN_ZKP_DEMO and (PROJECT/'privacy_zkp/package.json').exists() and shutil.which('node') and shutil.which('npm'):
        for args in (['npm','install','--no-audit','--no-fund'],['npm','run','build'],['npm','run','demo']):
            result=subprocess.run(args,cwd=PROJECT/'privacy_zkp',text=True,capture_output=True)
            print('ZKP command',args,'exit',result.returncode,result.stdout[-1500:],result.stderr[-1500:])
            if result.returncode: break
    else: print('Groth16 demo skipped (set RUN_ZKP_DEMO=True to run; Node/npm and internet access are needed). Local setup is demo-only, not production-secure.')
except Exception as exc: print('Optional ZKP check unavailable:',repr(exc))
"""),
md("## 11. Export artifacts\n\nThe run directory contains checkpoint versions, the best validation checkpoint, encoder and downstream heads, metrics, plots, dataset audit, config, and a short report. A ZIP is written under the requested results root for download from Kaggle's Output panel."),
code(r"""
# Persist the final in-memory model and heads separately; versioned run directory prevents collisions.
final_model_path=RUN_DIR/'final_model_checkpoint.pt'
torch.save({'epoch':int(history_rows[-1]['epoch']) if history_rows else 0,'online_encoder_state_dict':model.encoder_pair.context_encoder.state_dict(),'target_encoder_state_dict':model.encoder_pair.target_encoder.state_dict(),'predictor_state_dict':model.predictor.state_dict(),'model_metadata':{'schema_version':'expanded_v12','node_types':list(CANONICAL_ENTITY_TYPES),'edge_types':[list(x) for x in edge_types],'encoder_config':encoder_config.__dict__,'predictor_config':predictor_config.__dict__}},final_model_path)
torch.save({'threat_logistic_baseline':threat_model,'identity_logistic_baseline':identity_model},RUN_DIR/'downstream_baselines.joblib.pt')
encoder_path=RUN_DIR/'encoder_checkpoint.pt'; torch.save({'online_encoder_state_dict':model.encoder_pair.context_encoder.state_dict(),'target_encoder_state_dict':model.encoder_pair.target_encoder.state_dict(),'model_metadata':{'node_types':list(CANONICAL_ENTITY_TYPES),'edge_types':[list(x) for x in edge_types],'encoder_config':encoder_config.__dict__}},encoder_path)
torch.save({'threat_head':project_threat_head.state_dict(),'identity_head':project_identity_head.state_dict()},RUN_DIR/'downstream_heads.pt')
(RUN_DIR/'dataset_audit.json').write_text(json.dumps(audit,indent=2,default=str))
config_dump={'scale':SCALE,'seed':SEED,'device':str(DEVICE),'epochs':EPOCHS,'samples_per_epoch':SAMPLES_PER_EPOCH,'encoder_config':encoder_config.__dict__,'predictor_config':predictor_config.__dict__,'training_config':training_config.__dict__,'scheduler':'not implemented in project trainer','early_stopping':'not implemented in project trainer'}
(RUN_DIR/'configuration.json').write_text(json.dumps(config_dump,indent=2,default=str))
readme=f'''# Kaggle run {RUN_ID}\n\nScale: {SCALE}; device: {DEVICE}; seed: {SEED}.\n\nSee `evaluation_metrics.json` for held-out synthetic split scores. These are exploratory prototype results, not security performance claims.\n\nBest validation checkpoint: `{best_path.name if best_path else 'not available'}`.\n'''
(RUN_DIR/'README.md').write_text(readme)
archive=RESULTS_ROOT/f'dual_aspect_graph_jepa_{RUN_ID}.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as zf:
    for p in RUN_DIR.rglob('*'):
        if p.is_file(): zf.write(p,p.relative_to(RUN_DIR.parent))
print('Run output:',RUN_DIR)
print('Artifact ZIP:',archive)
print('Download these from Kaggle: Output panel -> Files -> dual_aspect_graph_jepa_results/')
""")]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10"},
})
nbf.validate(nb)
nbf.write(nb, NOTEBOOK)

include = ["src", "scripts/train_jepa.py", "scripts/generate_expanded_dataset.py", "scripts/export_private_audit.py", "scripts/verify_ro_tdm.py", "docs", "privacy_zkp", "data/expanded_v12/small", "data/expanded_v12/medium", "data/expanded_v12/large", "README.md", "requirements_phase4.txt"]
with zipfile.ZipFile(BUNDLE, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for rel in include:
        p = ROOT / rel
        if p.is_file():
            zf.write(p, Path("dual_aspect_graph_jepa") / rel)
        elif p.is_dir():
            for f in p.rglob("*"):
                if (f.is_file() and "__pycache__" not in f.parts and f.suffix not in {".pyc"}
                    and not ("privacy_zkp" in f.parts and ("node_modules" in f.parts or "build" in f.parts))):
                    zf.write(f, Path("dual_aspect_graph_jepa") / f.relative_to(ROOT))
    for rel in ("kaggle_transfer/kaggle_source.zip", "kaggle_transfer/medium_dataset.zip"):
        p = ROOT / rel
        if p.exists(): zf.write(p, Path("dual_aspect_graph_jepa/legacy_kaggle_reference") / p.name)

(ROOT / "PROJECT_AUDIT.md").write_text("""# Project audit\n\nAudit basis: original `synopsis_with_equations.docx`, source, tests, generated datasets, local outputs, and the archived Kaggle transfer files. No Kaggle browser execution was available during preparation.\n\n## Implemented and verified locally\n\n- Eight canonical node types and the graph conversion pipeline. The feature encoder emits 39 node features; its current 12-relation schema emits 45 edge features.\n- Synthetic run generation, train/validation/test run splits, dataset auditor, temporal features, and leakage-safe context/target sampling.\n- HGT context/target encoders, frozen EMA target, type-aware latent aggregation, predictor, masked Smooth L1 JEPA loss, optimizer, validation, checkpointing, and CPU training.\n- Att-LPA project variant and finite RO-TDM checker.\n- Threat and identity probe heads; limited DP count-release helper; Groth16 demo circuit/prover/verifier.\n- Prior recorded verification: 127 unit tests passed, 2 CUDA-only tests skipped; compile check and a medium CPU training run passed. The new deliverable checks are recorded separately in `KAGGLE_READINESS_REPORT.md`.\n\n## Implemented but not independently validated against the synopsis\n\n- The relation-attention Att-LPA code is a project variant; exact paper algorithm and hyperparameters were not reproduced independently.\n- Identity assurance uses majority-observed node identity labels and a small synthetic probe, not continuous deployed assurance.\n- DP utility is only for bounded synthetic event-category count releases; it does not cover model training/raw telemetry.\n- ZKP is a Groth16 research demo with one-party local setup; no Nova or production trusted setup.\n\n## Partial\n\n- Five-state RO-TDM has a finite-input invariant checker, not theorem-prover verification.\n- Threat detection and H/M/HM heads run as exploratory downstream probes; current identity result is weak.\n- Research benchmarks, calibration, repeated seeds, edge timing, and external data validation are incomplete.\n\n## Not implemented / not evidenced\n\n- Synopsis benchmark claims (>95% threat detection, 73.2% breach exposure reduction, sub-50 ms edge decisions, label-efficiency parity).\n- Nova proofs, production key ceremony, theorem-prover verification, edge deployment, ACT-KingKong/CMU/SCADA adapters, real telemetry, fatigue/cognitive features, and external-domain benchmarks.\n\n## Conflicts and compatibility\n\n- Original archived Kaggle source represents 10 relations and 43 edge features. Current local expanded-v12 source has 12 relations and 45 edge features; `SUPERVISES` and `DELEGATES_TO` are explicit project assumptions, not synopsis-defined relation names.\n- Both use 8 node types, 39 node features, and HGT/J EPA foundations, but relation metadata affects HGT weights. The old checkpoint cannot be assumed compatible.\n- Local current checkpoints for epochs 1-10 exist, including 5 and 6, but the old payload has no `model_metadata`; the archived Kaggle transfer has no checkpoint/notebook. The notebook preserves candidates and skips unverifiable legacy checkpoints.\n- New local checkpoints now include schema and architecture metadata. No old checkpoint was changed.\n""", encoding="utf-8")
(ROOT / "KAGGLE_UPLOAD_INSTRUCTIONS.md").write_text("""# Kaggle upload and run guide\n\n1. In this project folder, locate `Dual_Aspect_Graph_JEPA_Kaggle.ipynb` and `dual_aspect_graph_jepa_kaggle_bundle.zip`.\n2. In Kaggle, open **Datasets -> New Dataset**, upload the bundle ZIP, keep it private if desired, and create the dataset.\n3. Create a new Kaggle Notebook (or upload the `.ipynb` file). In the right-side **Input** panel, choose **Add Input** and attach the dataset you just created.\n4. In Notebook **Settings**, enable GPU if available. Internet is needed only if the runtime is missing a Python dependency. The notebook never installs/replaces PyTorch.\n5. Choose `SCALE = 'medium'` in Section 3 for the primary run; use `'small'` for a quick first run. Then select **Run All**.\n6. At completion, open Kaggle's **Output** files and download the `dual_aspect_graph_jepa_results` folder or its run ZIP.\n\nThe notebook extracts source/data from the attached bundle and uses project code. No Windows paths, local virtual environment, credentials, or manual source copying are needed. Large is optional and may take longer. Kaggle execution and GPU availability must be checked in your own notebook session; see the readiness report.\n\nIf a checkpoint is attached as another Kaggle Dataset, it will be discovered automatically. It is resumed only if it includes matching architecture metadata and exact parameter keys/shapes. Legacy checkpoints without metadata are preserved and skipped safely.\n""", encoding="utf-8")
(ROOT / "KAGGLE_READINESS_REPORT.md").write_text("""# Kaggle readiness report\n\n## Deliverables\n\n- `Dual_Aspect_Graph_JEPA_Kaggle.ipynb`: ordered setup, environment detection, dataset selection/audit, graph conversion, actual HGT-JEPA model/trainer, cautious checkpoint checks, training, downstream held-out evaluation/baselines, plots, optional privacy/governance demonstrations, and artifact ZIP export.\n- `dual_aspect_graph_jepa_kaggle_bundle.zip`: project source, generator, scripts, docs, privacy demo, current small/medium/large synthetic datasets, and preserved old Kaggle transfer archives. It excludes local training checkpoints.\n- Upload instructions, audit, and this report.\n\n## Verified locally for this deliverable\n\n- Notebook JSON validates with nbformat.\n- Bundle created from checked-in source/data; archive integrity and notebook code syntax are checked during build validation.\n- Current local environment previously passed 127 tests (2 CUDA-only skipped), compilation, medium CPU training, ZKP demo, and bounded RO-TDM checks; see README and recorded artifacts.\n- Current checkpoint inventory includes local epoch 5/6 files, each about 3.47 MB, but their payloads lack `model_metadata`. The older Kaggle source bundle has no checkpoints/notebook and uses 10 relations/43 edge features.\n\n## Not verified\n\n- This notebook has not run end-to-end in Kaggle. Kaggle account/session access and GPU execution were unavailable for this build. CUDA performance, Kaggle package image compatibility, runtime limits, and final notebook output remain to be confirmed by running it on Kaggle.\n- The local test suite and existing medium CPU run predate this notebook's full downstream diagnostic cells.\n\n## Known limitations and safe behavior\n\n- Current code uses 12 relations/45 edge features versus the archived Kaggle implementation's 10/43. HGT relation-specific parameter shapes mean this cannot be silently merged.\n- Local epoch 5/6 checkpoints cannot be safely identified by relation schema because they lack metadata. The notebook will not load them unless metadata is present and matches. They remain untouched.\n- The notebook default is medium/10 epochs/8 patches per epoch; training duration depends on Kaggle hardware. Trainer has no learning-rate scheduler or early stopping.\n- Data is synthetic. Test samples are run-separated, but the limited synthetic split is not external validation. Identity generalization may be weak.\n- Differential privacy, ZKP, Att-LPA, and governance utilities are scoped prototypes as described in `PROJECT_AUDIT.md`.\n""", encoding="utf-8")

guide_path = ROOT / "KAGGLE_UPLOAD_INSTRUCTIONS.md"
guide = guide_path.read_text(encoding="utf-8")
guide = guide.replace(
    "upload the bundle ZIP, keep it private if desired, and create the dataset.",
    "upload the bundle ZIP or its extracted project files, keep it private if desired, and create the dataset. The notebook accepts either the ZIP or an extracted source tree.",
).replace(
    "Create a new Kaggle Notebook (or upload the `.ipynb` file).",
    "Import `Dual_Aspect_Graph_JEPA_Kaggle.ipynb` into Kaggle. In the default starter notebook, use **File -> Import Notebook** and select the provided `.ipynb` file. Confirm it shows the project title and sections.",
)
guide_path.write_text(guide, encoding="utf-8")
readiness = ROOT / "KAGGLE_READINESS_REPORT.md"
report = readiness.read_text(encoding="utf-8")
report = report.replace(
    "- Bundle created from checked-in source/data; archive integrity and notebook code syntax are checked during build validation.\n",
    "- Bundle created from checked-in source/data; archive integrity and notebook code syntax are checked during build validation.\n- Executed the notebook cells as a local small-scale smoke run: one JEPA epoch completed, best validation checkpoint loaded, neural heads and linear baseline ran, plots/ZIP were written, DP audit completed, and finite RO-TDM checks passed. This is software-path verification, not Kaggle execution or research evidence.\n",
)
readiness.write_text(report, encoding="utf-8")
print(json.dumps({"notebook": str(NOTEBOOK), "bundle": str(BUNDLE), "bundle_bytes": BUNDLE.stat().st_size, "cells": len(cells)}))
