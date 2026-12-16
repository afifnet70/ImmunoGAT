import os, sys, subprocess, time, io, pickle, random, warnings, glob, copy, math, json, shutil
warnings.filterwarnings("ignore")

def _pip(p): subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", p],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for _m, _p in [("transformers", "transformers"), ("lime", "lime"), ("shap", "shap"), ("networkx", "networkx")]:
    try: __import__(_m)
    except ImportError: _pip(_p)

import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt, matplotlib.cm as cm, matplotlib.colors as mcolors
import networkx as nx
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LassoCV, Lasso, Ridge
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, cohen_kappa_score, matthews_corrcoef, confusion_matrix,
                             log_loss, roc_curve, precision_recall_curve)

CSV_PATH  = "Balanced_Immunogenic_Peptide_dataset.csv"
ESM_NAME  = "facebook/esm2_t33_650M_UR50D"
LLM_NAME  = "Qwen/Qwen2.5-1.5B-Instruct"
FS_LIST   = ["mRMR", "LASSO", "LLM"]
RUNS, EPOCHS, PATIENCE, SEED = 10, 100, 7, 42
K_FEATS, LLM_POOL = 64, 300
HP = dict(d=96, heads=2, layers=4, drop=0.24544, knn=16, gamma0=1.06168, lr=0.00358, wd=0.00735, ls=0.05059,
          fdrop=0.00481, noise=0.19575, ema=0.90216, mixup=0.0, rdrop=0.5, batch=32)
N_EXAMPLES, N_PER_CLASS_XAI = 4, 20
LIME_SAMPLES, LIME_SAMPLES_AGG, SHAP_SAMPLES, SHAP_SAMPLES_AGG = 1000, 300, 400, 200
OUT = "immunogat_outputs"
FAST = bool(os.environ.get("PEP_FAST"))
if FAST:
    RUNS, EPOCHS, N_EXAMPLES, N_PER_CLASS_XAI = 2, 3, 2, 2
    LIME_SAMPLES, LIME_SAMPLES_AGG, SHAP_SAMPLES, SHAP_SAMPLES_AGG = 60, 40, 40, 30
MOCK = bool(os.environ.get("PEP_MOCK") or FAST)
os.makedirs(OUT, exist_ok=True)
CLASS_NAMES = ["Non-immunogenic", "Immunogenic"]
C0, C1 = "#0077B6", "#E4003A"
FS_COL = {"mRMR": "#0077B6", "LASSO": "#00A878", "LLM": "#E4003A"}

plt.rcParams.update({"font.size": 18, "axes.labelsize": 20, "axes.titlesize": 20, "legend.fontsize": 15,
                     "xtick.labelsize": 16, "ytick.labelsize": 16, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": False, "axes.linewidth": 1.8,
                     "xtick.major.width": 1.8, "ytick.major.width": 1.8, "savefig.bbox": "tight"})
def save_fig(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); plt.show(); plt.close(fig); print(f"  saved {OUT}/{name}.pdf")

def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else "  (GPU strongly recommended)"))

path = CSV_PATH
if not os.path.exists(path):
    c = glob.glob("*Immunogenic*.csv") + glob.glob("/content/*.csv")
    if c: path = c[0]
    else:
        from google.colab import files
        path = list(files.upload().keys())[0]
df = pd.read_csv(path)
df["peptide"] = df["peptide"].str.strip().str.upper()
df = df.drop_duplicates(["peptide", "label"])
df = df[~df["peptide"].duplicated(keep=False)].reset_index(drop=True)
seqs, y = df["peptide"].tolist(), df["label"].astype(int).values
idx_all = np.arange(len(y))
print(f"Dataset: {len(df)} peptides | non-immunogenic {(y==0).sum()} | immunogenic {(y==1).sum()}  "
      f"(lengths {df.peptide.str.len().min()}-{df.peptide.str.len().max()})")

_ESM = {}
def get_esm():
    if "m" not in _ESM:
        from transformers import AutoTokenizer, AutoModel
        tok = AutoTokenizer.from_pretrained(ESM_NAME); mdl = AutoModel.from_pretrained(ESM_NAME).to(dev).eval()
        if dev.type == "cuda": mdl = mdl.half()
        _ESM["m"] = (tok, mdl)
    return _ESM["m"]

_MOCK_R = np.random.RandomState(0).randn(21, 128)
def embed_batch(seq_list, bs=64):
    """Mean-pooled ESM-2 embedding of any list of peptides (also used by LIME/SHAP with masked residues)."""
    if MOCK:
        aa = "ACDEFGHIKLMNPQRSTVWY"
        return np.array([np.array([s.count(a) / max(len(s), 1) for a in aa] + [len(s) / 25]) @ _MOCK_R for s in seq_list], dtype=np.float32)
    tok, mdl = get_esm(); out = []
    with torch.no_grad():
        for i in range(0, len(seq_list), bs):
            enc = tok(list(seq_list[i:i+bs]), return_tensors="pt", padding=True).to(dev)
            h = mdl(**enc).last_hidden_state.float()
            m = enc["attention_mask"].clone().float(); n = enc["attention_mask"].sum(1)
            m[:, 0] = 0; m[torch.arange(len(m)), n - 1] = 0
            out.append(((h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy())
    return np.vstack(out).astype(np.float32)

cache = f"esm_{ESM_NAME.split('/')[-1]}_{len(seqs)}.npy"
if os.path.exists(cache) and not MOCK: X = np.load(cache)
else:
    t0 = time.time(); X = embed_batch(seqs)
    if not MOCK: np.save(cache, X)
    print(f"ESM-2 extraction took {time.time()-t0:.0f}s")
print(f"Feature extraction (ESM-2): {X.shape}")

def _cohen(Xa, ya):
    m1, m0 = Xa[ya == 1].mean(0), Xa[ya == 0].mean(0)
    sp = np.sqrt((Xa[ya == 1].var(0) + Xa[ya == 0].var(0)) / 2) + 1e-9
    return (m1 - m0) / sp, m1, m0

def rank_mrmr(Xa, ya):
    rel = mutual_info_classif(Xa, ya, random_state=SEED); C = np.nan_to_num(np.abs(np.corrcoef(Xa, rowvar=False)))
    sel = [int(np.argmax(rel))]; red = C[sel[0]].copy(); ok = np.ones(len(rel), bool); ok[sel[0]] = False
    while len(sel) < K_FEATS:
        sc_ = rel - red / len(sel); sc_[~ok] = -np.inf
        j = int(np.argmax(sc_)); sel.append(j); ok[j] = False; red += C[j]
    return np.array(sel)

def rank_lasso(Xa, ya):
    m = LassoCV(alphas=np.logspace(-3.5, 0, 40), cv=5, max_iter=50000, random_state=SEED, n_jobs=-1).fit(Xa, ya)
    a, coef = m.alpha_, m.coef_
    for _ in range(6):
        if (coef != 0).sum() >= 16: break
        a /= 3; coef = Lasso(alpha=a, max_iter=50000).fit(Xa, ya).coef_
    d, _, _ = _cohen(Xa, ya)
    return np.lexsort((-np.abs(d), -np.abs(coef)))[:K_FEATS]

_LM = {}
def get_llm():
    if "fail" in _LM: raise RuntimeError("LLM unavailable")
    if "m" in _LM: return _LM["m"]
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        try: name = LLM_NAME; tk = AutoTokenizer.from_pretrained(name)
        except Exception: name = "Qwen/Qwen2.5-0.5B-Instruct"; tk = AutoTokenizer.from_pretrained(name)
        lm = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16 if dev.type == "cuda" else torch.float32).to(dev).eval()
        tk.padding_side = "left"
        if tk.pad_token is None: tk.pad_token = tk.eos_token
        _LM["m"] = (tk, lm, name); return _LM["m"]
    except Exception:
        _LM["fail"] = True; raise

def rank_llm(Xa, ya):
    """LLM-Select style: a local open LLM rates each candidate feature 0-9 from its statistics."""
    D = Xa.shape[1]; mi = mutual_info_classif(Xa, ya, random_state=SEED); mi_rank = (-mi).argsort().argsort() + 1
    d, m1, m0 = _cohen(Xa, ya); cand = np.argsort(-np.abs(d))[:min(LLM_POOL, D)]
    C = np.nan_to_num(np.abs(np.corrcoef(Xa[:, cand], rowvar=False)))
    red = np.array([C[i, :i].max() if i > 0 else 0.0 for i in range(len(cand))])
    try:
        tk, lm, name = get_llm()
        digit_ids = [tk.encode(str(i), add_special_tokens=False)[0] for i in range(10)]
        sys_msg = ("You are an expert in bioinformatics and machine learning. You help choose which "
                   "protein-language-model embedding dimensions to keep for classifying immunogenic vs "
                   "non-immunogenic peptides.")
        texts = []
        for i, j in enumerate(cand):
            u = (f"Task: binary classification (1 = immunogenic, 0 = non-immunogenic) from ESM-2 embedding dimensions.\n"
                 f"Candidate feature: esm_dim_{j}\n"
                 f"Standardised mean, class 1: {m1[j]:.2f}\nStandardised mean, class 0: {m0[j]:.2f}\n"
                 f"Cohen's d (class separation): {d[j]:.2f}\n"
                 f"Mutual information with label: {mi[j]:.3f} (rank {mi_rank[j]} of {D})\n"
                 f"Max |correlation| with a stronger candidate feature: {red[i]:.2f} (high = redundant)\n"
                 f"Rate how useful it is to KEEP this feature, from 0 (useless or redundant) to 9 "
                 f"(strongly informative and not redundant). Answer with a single digit.")
            texts.append(tk.apply_chat_template([{"role": "system", "content": sys_msg},
                                                 {"role": "user", "content": u}],
                                                tokenize=False, add_generation_prompt=True))
        scores = []
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                enc = tk(texts[i:i+16], return_tensors="pt", padding=True).to(dev)
                lg = lm(**enc).logits[:, -1, :][:, digit_ids].float()
                scores += (torch.softmax(lg, -1) * torch.arange(10, device=dev)).sum(-1).cpu().tolist()
        scores = np.array(scores)
    except Exception as e:
        if "warned" not in _LM: print(f"  !! LLM could not be loaded ({type(e).__name__}); using a statistics-only fallback score."); _LM["warned"] = 1
        scores = np.abs(d[cand]) * (1 - red)
    return cand[np.lexsort((-np.abs(d[cand]), -scores))]

RANKERS = {"mRMR": rank_mrmr, "LASSO": rank_lasso, "LLM": rank_llm}

def build_prior(Xs, knn):
    K = Xs.shape[1]; C = np.nan_to_num(np.abs(np.corrcoef(Xs, rowvar=False))); np.fill_diagonal(C, 0)
    kk = min(knn, K - 1); nb = np.argsort(-C, axis=1)[:, :kk]; r = np.repeat(np.arange(K), kk)
    M = np.zeros((K, K), dtype=np.float32); M[r, nb.ravel()] = C[r, nb.ravel()]
    M = np.maximum(M, M.T); np.fill_diagonal(M, 1.0); return torch.tensor(M)

class PRGLayer(nn.Module):
    def __init__(s, d, heads, prior, drop, gamma0):
        super().__init__()
        s.H, s.dk, s.keep, s.last = heads, d // heads, False, None
        s.Wl = nn.Linear(d, d, bias=False); s.Wr = nn.Linear(d, d, bias=False); s.Wv = nn.Linear(d, d, bias=False)
        s.a = nn.Parameter(torch.randn(heads, s.dk) * 0.2)
        s.gamma = nn.Parameter(torch.full((heads,), float(gamma0)))
        s.register_buffer("prior", prior)
        s.out = nn.Linear(d, d); s.gate = nn.Linear(2 * d, d)
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        s.drop = nn.Dropout(drop)
    def forward(s, h):
        B, K, d = h.shape
        l = s.Wl(h).view(B, K, 1, s.H, s.dk); r = s.Wr(h).view(B, 1, K, s.H, s.dk)
        e = (F.leaky_relu(l + r, 0.2) * s.a).sum(-1)
        e = e + s.prior.view(1, K, K, 1) * s.gamma.view(1, 1, 1, -1)
        sm = torch.softmax(e, dim=2)
        if s.keep: s.last = sm.detach()
        m = s.out(torch.einsum("bijh,bjhd->bihd", s.drop(sm), s.Wv(h).view(B, K, s.H, s.dk)).reshape(B, K, d))
        h = s.ln1(h + s.drop(torch.sigmoid(s.gate(torch.cat([h, m], -1))) * m))
        return s.ln2(h + s.drop(s.ffn(h)))

class ImmunoGAT(nn.Module):
    def __init__(s, K, prior, hp):
        super().__init__()
        d = hp["d"]
        s.inp = nn.Linear(1, d); s.pos = nn.Parameter(torch.randn(K, d) * 0.1); s.val = nn.Parameter(torch.randn(K, d) * 0.1)
        s.ln0 = nn.LayerNorm(d)
        s.layers = nn.ModuleList([PRGLayer(d, hp["heads"], prior, hp["drop"], hp["gamma0"]) for _ in range(hp["layers"])])
        s.q = nn.Parameter(torch.randn(d) * 0.1)
        s.head = nn.Sequential(nn.Dropout(hp["drop"]), nn.Linear(4 * d, d), nn.GELU(), nn.Dropout(hp["drop"]), nn.Linear(d, 1))
        s.wide = nn.Linear(K, 1)
    def forward(s, x, return_z=False):
        h = s.ln0(s.inp(x) + s.pos + x * s.val); first = None
        for i, l in enumerate(s.layers):
            h = l(h)
            if i == 0: first = h
        w = torch.softmax((h @ s.q) / math.sqrt(h.size(-1)), dim=1).unsqueeze(-1)
        z = torch.cat([(w * h).sum(1), h.mean(1), h.max(1).values, first.mean(1)], 1)
        o = (s.head(z) + s.wide(x.squeeze(-1))).squeeze(-1)
        return (o, z) if return_z else o

def logits_eval(model, A, with_z=False):
    x = torch.tensor(A, dtype=torch.float32).unsqueeze(-1).to(dev); L, Z = [], []
    with torch.no_grad():
        for i in range(0, len(x), 64):
            o, z = model(x[i:i+64], return_z=True); L.append(o); Z.append(z)
    L = torch.cat(L).cpu().numpy().astype(np.float64)
    return (L, torch.cat(Z).cpu().numpy()) if with_z else L
sigmoid = lambda a: 1 / (1 + np.exp(-a))

def fit_immunogat(Atr, btr, Ava, bva, hp, seed):
    seed_all(seed); K = Atr.shape[1]; prior = build_prior(Atr, hp["knn"])
    model = ImmunoGAT(K, prior.to(dev), hp).to(dev); ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    T = lambda z: torch.tensor(z, dtype=torch.float32).unsqueeze(-1).to(dev)
    Xt = T(Atr); yt = torch.tensor(btr, dtype=torch.float32, device=dev)
    hist = dict(train_loss=[], val_loss=[], train_acc=[], val_acc=[]); n, best, state, bad = len(Xt), 1e9, None, 0
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n, hp["batch"]):
            ix = perm[i:i + hp["batch"]]; xb, yb = Xt[ix], yt[ix] * (1 - hp["ls"]) + hp["ls"] / 2
            if hp["fdrop"] > 0: xb = xb * (torch.rand_like(xb) > hp["fdrop"]).float()
            if hp["noise"] > 0: xb = xb + hp["noise"] * torch.randn_like(xb)
            l1 = model(xb); loss = F.binary_cross_entropy_with_logits(l1, yb)
            if hp["rdrop"] > 0:
                l2 = model(xb); loss = 0.5 * (loss + F.binary_cross_entropy_with_logits(l2, yb)) + hp["rdrop"] * F.mse_loss(l1, l2)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(hp["ema"]).add_(pm.detach(), alpha=1 - hp["ema"])
        sched.step()
        lt, lv = logits_eval(ema, Atr), logits_eval(ema, Ava)
        hist["train_loss"].append(log_loss(btr, np.clip(sigmoid(lt), 1e-7, 1 - 1e-7), labels=[0, 1]))
        hist["val_loss"].append(log_loss(bva, np.clip(sigmoid(lv), 1e-7, 1 - 1e-7), labels=[0, 1]))
        hist["train_acc"].append(accuracy_score(btr, (lt > 0).astype(int))); hist["val_acc"].append(accuracy_score(bva, (lv > 0).astype(int)))
        if hist["val_loss"][-1] < best - 1e-4: best, state, bad = hist["val_loss"][-1], copy.deepcopy(ema.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE: break
    ema.load_state_dict(state); ema.eval()
    if dev.type == "cuda": torch.cuda.synchronize()
    buf = io.BytesIO(); torch.save(ema.state_dict(), buf)
    return ema, hist, time.time() - t0, buf.getbuffer().nbytes / 1024

def all_metrics(yt, p, t, size_kb, epochs):
    p = np.clip(p, 1e-7, 1 - 1e-7); yh = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, yh, labels=[0, 1]).ravel()
    return dict(Acc=accuracy_score(yt, yh), Precision=precision_score(yt, yh, zero_division=0),
                Recall=recall_score(yt, yh, zero_division=0), F1=f1_score(yt, yh, zero_division=0),
                AUC=roc_auc_score(yt, p), PR_AUC=average_precision_score(yt, p), CSI=tp / max(tp + fn + fp, 1),
                Kappa=cohen_kappa_score(yt, yh), MCC=matthews_corrcoef(yt, yh), Loss=log_loss(yt, p, labels=[0, 1]),
                Time_s=t, Size_KB=size_kb, Epochs=epochs)
METS = ["Acc", "Precision", "Recall", "F1", "AUC", "PR_AUC", "CSI", "Kappa", "MCC", "Loss"]

print(f"\n########## TRAINING ImmunoGAT: {RUNS} runs x {len(FS_LIST)} feature-selection techniques "
      f"({EPOCHS} epochs max, early stopping patience {PATIENCE}) ##########")
records, store, arts = [], {fs: [] for fs in FS_LIST}, {}
for run in range(RUNS):
    sd = SEED + run
    tr_va, te = train_test_split(idx_all, test_size=0.15, stratify=y, random_state=sd)
    tr, va = train_test_split(tr_va, test_size=0.15 / 0.85, stratify=y[tr_va], random_state=sd)
    sc = StandardScaler().fit(X[tr]); Atr0, Ava0, Ate0 = sc.transform(X[tr]), sc.transform(X[va]), sc.transform(X[te])
    ytr, yva, yte = y[tr], y[va], y[te]
    for fs in FS_LIST:
        idx = RANKERS[fs](Atr0, ytr)[:K_FEATS]
        model, hist, t, sz = fit_immunogat(Atr0[:, idx], ytr, Ava0[:, idx], yva, HP, sd)
        p = sigmoid(logits_eval(model, Ate0[:, idx])); m = all_metrics(yte, p, t, sz, len(hist["val_loss"]))
        records.append(dict(FeatureSel=fs, Run=run + 1, **m)); store[fs].append(dict(hist=hist, y=yte, p=p))
        print(f"  run {run+1:>2}/{RUNS} {fs:<6} epochs={m['Epochs']:>3}  Acc={m['Acc']:.3f} F1={m['F1']:.3f} "
              f"AUC={m['AUC']:.3f} MCC={m['MCC']:.3f} Loss={m['Loss']:.3f}")
        if run == 0: arts[fs] = dict(model=model, sc=sc, idx=idx, tr=tr, va=va, te=te, A=Atr0[:, idx], ytr=ytr)
_LM.clear(); torch.cuda.empty_cache()

res = pd.DataFrame(records); res.to_csv(f"{OUT}/immunogat_runs.csv", index=False)
ms = METS + ["Time_s", "Size_KB", "Epochs"]
mean, std = res.groupby("FeatureSel")[ms].mean().loc[FS_LIST], res.groupby("FeatureSel")[ms].std().loc[FS_LIST]
summary = pd.DataFrame({m: [f"{a:.4f} +- {b:.4f}" if m not in ("Time_s", "Size_KB", "Epochs") else f"{a:.1f} +- {b:.1f}"
                            for a, b in zip(mean[m], std[m])] for m in ms}, index=FS_LIST)
summary.to_csv(f"{OUT}/immunogat_summary_mean_std.csv")
pd.set_option("display.width", 300, "display.max_columns", 30)
print(f"\n########## TEST RESULTS: mean +- std over {RUNS} runs ##########"); print(summary.to_string())
BEST_FS = mean["MCC"].idxmax()
print("\n" + "=" * 78 + f"\nBEST FEATURE-SELECTION FOR ImmunoGAT: {BEST_FS}   "
      f"(Acc {mean.loc[BEST_FS,'Acc']:.4f}, F1 {mean.loc[BEST_FS,'F1']:.4f}, AUC {mean.loc[BEST_FS,'AUC']:.4f}, "
      f"MCC {mean.loc[BEST_FS,'MCC']:.4f}, Loss {mean.loc[BEST_FS,'Loss']:.4f})\n" + "=" * 78)

print("\nFigures: learning curves, confusion matrices, ROC / PR ...")
def padmean(L):
    M = np.full((len(L), max(map(len, L))), np.nan)
    for i, a in enumerate(L): M[i, :len(a)] = a
    return M, np.nanmean(M, 0)

fig, axs = plt.subplots(2, 3, figsize=(24, 10), sharey="row")
for j, fs in enumerate(FS_LIST):
    for r, (key, yl) in enumerate((("loss", "Loss (log-loss)"), ("acc", "Accuracy"))):
        ax = axs[r, j]
        for nm, col in (("train", C0), ("val", C1)):
            M, mu = padmean([h["hist"][f"{nm}_{key}"] for h in store[fs]])
            for row in M: ax.plot(np.arange(1, len(row) + 1), row, color=col, alpha=0.18, lw=1.4)
            ax.plot(np.arange(1, len(mu) + 1), mu, color=col, lw=3.6, label=f"{'Training' if nm=='train' else 'Validation'} (mean)")
        ax.set_xlabel("Epoch"); ax.set_ylabel(yl if j == 0 else "")
        if r == 0: ax.set_title(f"ImmunoGAT + {fs}")
        if r == 0 and j == 0: ax.legend(frameon=False)
plt.tight_layout(); save_fig(fig, "fig_loss_accuracy_curves")

fig, axs = plt.subplots(1, 3, figsize=(24, 7))
for ax, fs in zip(axs, FS_LIST):
    cmat = sum(confusion_matrix(s_["y"], (s_["p"] >= 0.5).astype(int), labels=[0, 1]) for s_ in store[fs])
    pct = cmat / cmat.sum(1, keepdims=True) * 100
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for a in range(2):
        for b in range(2):
            ax.text(b, a, f"{pct[a, b]:.1f}%\n(n = {cmat[a, b]})", ha="center", va="center", fontsize=22, fontweight="bold",
                    color="white" if pct[a, b] > 55 else "#08306B")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(["Non-\nimmunogenic", "Immunogenic"]); ax.set_yticklabels(["Non-\nimmunogenic", "Immunogenic"])
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label"); ax.set_title(f"{fs} (pooled over {RUNS} runs)")
    for s_ in ax.spines.values(): s_.set_visible(False)
plt.tight_layout(); save_fig(fig, "fig_confusion_matrices")

grid = np.linspace(0, 1, 201); fig, axs = plt.subplots(1, 2, figsize=(22, 8))
for fs in FS_LIST:
    tprs, precs, aucs, aps = [], [], [], []
    for s_ in store[fs]:
        f_, t_, _ = roc_curve(s_["y"], s_["p"]); tprs.append(np.interp(grid, f_, t_)); aucs.append(roc_auc_score(s_["y"], s_["p"]))
        pr, rc, _ = precision_recall_curve(s_["y"], s_["p"]); precs.append(np.interp(grid, rc[::-1], pr[::-1])); aps.append(average_precision_score(s_["y"], s_["p"]))
    tm, ts = np.mean(tprs, 0), np.std(tprs, 0); pm_, ps_ = np.mean(precs, 0), np.std(precs, 0)
    axs[0].plot(grid, tm, color=FS_COL[fs], lw=3.6, label=f"{fs} (AUC = {np.mean(aucs):.3f} ± {np.std(aucs):.3f})")
    axs[0].fill_between(grid, np.clip(tm - ts, 0, 1), np.clip(tm + ts, 0, 1), color=FS_COL[fs], alpha=0.15)
    axs[1].plot(grid, pm_, color=FS_COL[fs], lw=3.6, label=f"{fs} (AP = {np.mean(aps):.3f} ± {np.std(aps):.3f})")
    axs[1].fill_between(grid, np.clip(pm_ - ps_, 0, 1), np.clip(pm_ + ps_, 0, 1), color=FS_COL[fs], alpha=0.15)
axs[0].plot([0, 1], [0, 1], "--", color="gray", lw=2); axs[0].set_xlabel("False positive rate"); axs[0].set_ylabel("True positive rate"); axs[0].set_title("ROC curve (mean ± SD, 10 runs)")
axs[1].axhline(0.5, ls="--", color="gray", lw=2); axs[1].set_xlabel("Recall"); axs[1].set_ylabel("Precision"); axs[1].set_title("Precision-recall curve (mean ± SD, 10 runs)")
for ax in axs: ax.legend(frameon=False, loc="lower right" if ax is axs[0] else "lower left"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
plt.tight_layout(); save_fig(fig, "fig_roc_pr_curves")

print("\nFigures: t-SNE (before FE, after FE, after FS, after prediction) ...")
def tsne2(Z):
    Z = np.asarray(Z, float)
    if Z.shape[1] > 50: Z = PCA(50, random_state=SEED).fit_transform(Z)
    return TSNE(2, perplexity=min(30, (len(Z) - 1) // 3), init="pca", learning_rate="auto", random_state=SEED).fit_transform(Z)
AA = "ACDEFGHIKLMNPQRSTVWY"
def onehot(s, L=25):
    M = np.zeros((L, 20))
    for i, c in enumerate(s[:L]):
        if c in AA: M[i, AA.index(c)] = 1
    return M.ravel()
def scat(ax, E, lab, title):
    for c_, col, nm in ((0, C0, CLASS_NAMES[0]), (1, C1, CLASS_NAMES[1])):
        ax.scatter(E[lab == c_, 0], E[lab == c_, 1], s=55, color=col, alpha=0.85, edgecolor="white", linewidth=0.6, label=nm)
    ax.set_title(title, fontsize=19); ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2"); ax.set_xticks([]); ax.set_yticks([])

fig, axs = plt.subplots(2, 3, figsize=(24, 15)); axs = axs.ravel()
scat(axs[0], tsne2(np.array([onehot(s) for s in seqs])), y, "Before feature extraction\n(raw one-hot sequence)")
scat(axs[1], tsne2(StandardScaler().fit_transform(X)), y, f"After feature extraction\n(ESM-2, {X.shape[1]}-d)")
for k, fs in enumerate(FS_LIST):
    a_ = arts[fs]; scat(axs[2 + k], tsne2(a_["sc"].transform(X)[:, a_["idx"]]), y, f"After feature selection\n({fs}, {K_FEATS} features)")
ab = arts[BEST_FS]; Aall = ab["sc"].transform(X)[:, ab["idx"]]; lg, Z = logits_eval(ab["model"], Aall, with_z=True); pred = (lg > 0).astype(int)
E = tsne2(Z); ax = axs[5]
for c_, col in ((0, C0), (1, C1)):
    m_ = (pred == c_); ax.scatter(E[m_, 0], E[m_, 1], s=55, color=col, alpha=0.85, edgecolor="white", linewidth=0.6, label=f"Predicted {CLASS_NAMES[c_].lower()}")
tm_ = np.zeros(len(y), bool); tm_[ab["te"]] = True; ax.scatter(E[tm_, 0], E[tm_, 1], s=120, facecolors="none", edgecolors="black", linewidths=1.6, label="Test peptides")
wr = tm_ & (pred != y); ax.scatter(E[wr, 0], E[wr, 1], s=150, marker="X", color="black", label="Test errors")
ax.set_title(f"After prediction\n(ImmunoGAT latent, {BEST_FS})", fontsize=19); ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2"); ax.set_xticks([]); ax.set_yticks([])
axs[0].legend(frameon=False, loc="best"); ax.legend(frameon=False, loc="best", fontsize=13)
plt.tight_layout(); save_fig(fig, "fig_tsne_stages")

print("\nFigure: inner graph of ImmunoGAT ...")
model, idxs = ab["model"], ab["idx"]; K = len(idxs); Ate_b = ab["sc"].transform(X[ab["te"]])[:, idxs]
def mean_attention(model, A):
    for l in model.layers: l.keep = True
    acc = [np.zeros((K, K)) for _ in model.layers]; x = torch.tensor(A, dtype=torch.float32).unsqueeze(-1).to(dev)
    with torch.no_grad():
        for i in range(0, len(x), 64):
            model(x[i:i+64])
            for li, l in enumerate(model.layers): acc[li] += l.last.mean(-1).sum(0).cpu().numpy()
    for l in model.layers: l.keep = False
    return [a / len(x) for a in acc]
ATT = mean_attention(model, Ate_b); prior = model.layers[0].prior.cpu().numpy()
dval, _, _ = _cohen(ab["A"], ab["ytr"])
Gp = nx.Graph(); Gp.add_nodes_from(range(K))
for i in range(K):
    for j in range(i + 1, K):
        if prior[i, j] > 0: Gp.add_edge(i, j, weight=float(prior[i, j]))
pos = nx.spring_layout(Gp, weight="weight", seed=SEED, k=1.6 / math.sqrt(K), iterations=200)
vm = max(abs(dval).max(), 1e-6); cmap = cm.coolwarm; norm = mcolors.Normalize(-vm, vm)
def draw(ax, edges, wts, in_att, title, lab_n=8):
    ax.set_axis_off(); w = np.asarray(wts); w = (w - w.min()) / (np.ptp(w) + 1e-9)
    nx.draw_networkx_edges(Gp, pos, edgelist=edges, width=0.6 + 4.5 * w, edge_color=cm.Greys(0.35 + 0.55 * w), alpha=0.75, ax=ax)
    ia = (in_att - in_att.min()) / (np.ptp(in_att) + 1e-9)
    nx.draw_networkx_nodes(Gp, pos, node_size=120 + 1500 * ia, node_color=[cmap(norm(v)) for v in dval], edgecolors="black", linewidths=1.0, ax=ax)
    top = np.argsort(-in_att)[:lab_n]
    nx.draw_networkx_labels(Gp, pos, labels={int(i): f"{idxs[i]}" for i in top}, font_size=12, font_weight="bold", ax=ax)
    ax.set_title(title, fontsize=19)
pe = list(Gp.edges()); pw = [Gp[a][b]["weight"] for a, b in pe]
fig, axs = plt.subplots(1, 3, figsize=(27, 9.5))
draw(axs[0], pe, pw, np.asarray(prior).sum(0), f"Correlation-graph prior\n({K} feature nodes, kNN = {HP['knn']})")
for ax, li, nm in ((axs[1], 0, "layer 1"), (axs[2], len(ATT) - 1, f"layer {len(ATT)}")):
    S = (ATT[li] + ATT[li].T) / 2; iu = np.triu_indices(K, 1); thr = np.percentile(S[iu], 96)
    ed = [(a, b) for a, b in zip(*iu) if S[a, b] >= thr]
    draw(ax, ed, [S[a, b] for a, b in ed], ATT[li].mean(0), f"Learned attention graph, {nm}\n(top 4% edges, mean over heads)")
cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs, fraction=0.012, pad=0.01)
cb.set_label("Feature effect size (Cohen's d: immunogenic minus non-immunogenic)", fontsize=16)
save_fig(fig, "fig_inner_graph")
print("  Node = one selected ESM-2 feature (label = ESM-2 dimension index), node size = attention received, "
      "edge width = prior correlation / attention weight.")

print("\nExplainability: LIME + SHAP on the end-to-end pipeline (peptide -> ESM-2 -> selected features -> ImmunoGAT) ...")
def predict_seqs(seq_list):
    E_ = embed_batch(list(seq_list)); return sigmoid(logits_eval(ab["model"], ab["sc"].transform(E_)[:, idxs]))
def masked(seq, masks): return ["".join(c if m > 0.5 else "X" for c, m in zip(seq, row)) for row in np.asarray(masks)]

def lime_residues(seq, n_samples):
    f = lambda strs: (lambda p: np.c_[1 - p, p])(predict_seqs(list(strs)))
    try:
        from lime.lime_text import LimeTextExplainer
        ex = LimeTextExplainer(class_names=CLASS_NAMES, char_level=True, bow=False, mask_string="X", random_state=SEED)
        exp = ex.explain_instance(seq, f, labels=(1,), num_features=len(seq), num_samples=n_samples)
        w = np.zeros(len(seq))
        for i_, wt in exp.as_map()[1]: w[i_] = wt
        return w
    except Exception as e:
        print(f"  (lime package failed: {type(e).__name__}; using built-in LIME)"); rng = np.random.RandomState(SEED)
        Zm = rng.binomial(1, 0.5, (n_samples, len(seq))); Zm[0] = 1; p = predict_seqs(masked(seq, Zm))
        dist = 1 - Zm.sum(1) / (np.sqrt(np.maximum(Zm.sum(1), 1)) * np.sqrt(len(seq)))
        return Ridge(alpha=1.0).fit(Zm, p, sample_weight=np.exp(-(dist ** 2) / 0.25 ** 2)).coef_

def shap_residues(seq, n_samples):
    import shap
    L = len(seq); ex = shap.KernelExplainer(lambda M: predict_seqs(masked(seq, M)), np.zeros((1, L)))
    return np.asarray(ex.shap_values(np.ones((1, L)), nsamples=n_samples, silent=True)).reshape(-1)[:L]

te_idx = ab["te"]; p_te = predict_seqs([seqs[i] for i in te_idx]); ex_rows = []
for c_ in (1, 0):
    cand = [(abs(p_te[k] - 0.5), te_idx[k], p_te[k]) for k in range(len(te_idx)) if y[te_idx[k]] == c_ and ((p_te[k] >= 0.5) == bool(c_))]
    ex_rows += [(i_, p_) for _, i_, p_ in sorted(cand, reverse=True)[:max(1, N_EXAMPLES // 2)]]
ex_rows = ex_rows[:N_EXAMPLES]; rows_attr = []; EXP = []
for i_, p_ in ex_rows:
    s_ = seqs[i_]; wl, ws = lime_residues(s_, LIME_SAMPLES), shap_residues(s_, SHAP_SAMPLES); EXP.append((s_, y[i_], p_, wl, ws))
    for pos_, (a_, l_, s2) in enumerate(zip(s_, wl, ws)): rows_attr += [dict(Peptide=s_, Pos=pos_ + 1, AA=a_, Method="LIME", Weight=l_), dict(Peptide=s_, Pos=pos_ + 1, AA=a_, Method="SHAP", Weight=s2)]

def explain_figure(method, which, fname):
    n = len(EXP); fig = plt.figure(figsize=(25, 3.9 * n)); gs = fig.add_gridspec(n, 3, width_ratios=[1.0, 1.25, 2.4], wspace=0.28, hspace=0.55)
    for r, (s_, ytrue, p_, wl, ws) in enumerate(EXP):
        w = wl if which == "lime" else ws; L = len(s_)
        a1 = fig.add_subplot(gs[r, 0]); a1.barh([0, 1], [1 - p_, p_], color=[C0, C1], height=0.55); a1.set_xlim(0, 1.25)
        a1.set_yticks([0, 1]); a1.set_yticklabels(["Non-immunogenic", "Immunogenic"], fontsize=16); a1.invert_yaxis()
        for k, v in enumerate([1 - p_, p_]): a1.text(v + 0.02, k, f"{v:.2f}", va="center", fontsize=17)
        a1.set_title("Prediction probabilities", fontsize=18, loc="left"); a1.set_xlabel(f"True class: {CLASS_NAMES[ytrue]}", fontsize=15)
        a2 = fig.add_subplot(gs[r, 1]); top = np.argsort(-np.abs(w))[:10]; top = top[np.argsort(-np.abs(w[top]))]
        a2.barh(range(len(top)), w[top], color=[C1 if v > 0 else "#2A9D8F" for v in w[top]], height=0.7); a2.invert_yaxis()
        a2.set_yticks(range(len(top))); a2.set_yticklabels([f"{s_[i]}{i+1}" for i in top], fontsize=16); a2.axvline(0, color="black", lw=1.5)
        for k, i in enumerate(top): a2.text(w[i] + (0.004 if w[i] >= 0 else -0.004) * max(np.abs(w).max(), 1e-3) / 0.05, k, f"{abs(w[i]):.2f}", va="center", ha="left" if w[i] >= 0 else "right", fontsize=13)
        if r == 0: a2.set_title(f"{which.upper()}: residue weights\n(teal: non-immunogenic   red: immunogenic)", fontsize=17)
        a3 = fig.add_subplot(gs[r, 2]); a3.set_xlim(0, max(L, 25)); a3.set_ylim(-1.0, 1.5); a3.axis("off"); mx = np.abs(w).max() + 1e-9
        for i, (ch, v) in enumerate(zip(s_, w)):
            col = np.array(mcolors.to_rgb(C1 if v > 0 else "#2A9D8F")); a = min(1.0, abs(v) / mx)
            a3.add_patch(plt.Rectangle((i + 0.04, 0), 0.92, 1.0, facecolor=col, alpha=0.10 + 0.9 * a, edgecolor="none"))
            a3.text(i + 0.5, 0.5, ch, ha="center", va="center", fontsize=21, fontweight="bold"); a3.text(i + 0.5, -0.32, str(i + 1), ha="center", va="center", fontsize=10, color="gray")
        if r == 0: a3.set_title("Peptide with highlighted residues", fontsize=18, loc="left")
    save_fig(fig, fname)
explain_figure("LIME", "lime", "fig_lime_examples"); explain_figure("SHAP", "shap", "fig_shap_examples")

print("  aggregating LIME/SHAP over test peptides ...")
agg = []
for c_ in (0, 1):
    pool_ = [i for i in te_idx if y[i] == c_][:N_PER_CLASS_XAI]
    for i_ in pool_:
        s_ = seqs[i_]; wl, ws = lime_residues(s_, LIME_SAMPLES_AGG), shap_residues(s_, SHAP_SAMPLES_AGG)
        for pos_, (a_, l_, s2) in enumerate(zip(s_, wl, ws)): agg += [dict(AA=a_, Pos=pos_ + 1, Method="LIME", Weight=l_), dict(AA=a_, Pos=pos_ + 1, Method="SHAP", Weight=s2)]
agg = pd.DataFrame(agg); pd.concat([pd.DataFrame(rows_attr), agg.assign(Peptide="aggregate")]).to_csv(f"{OUT}/residue_attributions.csv", index=False)
fig, axs = plt.subplots(1, 3, figsize=(30, 7.5)); order = [a for a in AA if a in set(agg.AA)]
absm = agg.assign(A=agg.Weight.abs()).groupby(["Method", "AA"]).A.mean().unstack(0).reindex(order); absm = absm / absm.max()
absm = absm.sort_values("SHAP", ascending=False); xs = np.arange(len(absm)); w_ = 0.4
axs[0].bar(xs - w_ / 2, absm["LIME"], w_, color="#FF8C00", label="LIME"); axs[0].bar(xs + w_ / 2, absm["SHAP"], w_, color="#7B2CBF", label="SHAP")
axs[0].set_xticks(xs); axs[0].set_xticklabels(absm.index, fontsize=18, fontweight="bold"); axs[0].set_ylabel("Mean |attribution| (scaled)"); axs[0].set_title("Amino acids hit most"); axs[0].legend(frameon=False)
sg = agg[agg.Method == "SHAP"].groupby("AA").Weight.mean().reindex(order).sort_values()
axs[1].bar(range(len(sg)), sg.values, color=[C1 if v > 0 else "#2A9D8F" for v in sg.values]); axs[1].axhline(0, color="black", lw=1.5)
axs[1].set_xticks(range(len(sg))); axs[1].set_xticklabels(sg.index, fontsize=18, fontweight="bold"); axs[1].set_ylabel("Mean SHAP value"); axs[1].set_title("Direction of effect\n(red: towards immunogenic)")
for mth, col in (("LIME", "#FF8C00"), ("SHAP", "#7B2CBF")):
    pr_ = agg[agg.Method == mth].assign(A=lambda d: d.Weight.abs()).groupby("Pos").A.mean(); axs[2].plot(pr_.index, pr_.values / pr_.max(), "-o", color=col, lw=3.4, ms=8, label=mth)
axs[2].set_xlabel("Residue position"); axs[2].set_ylabel("Mean |attribution| (scaled)"); axs[2].set_title("Positions hit most"); axs[2].legend(frameon=False)
plt.tight_layout(); save_fig(fig, "fig_amino_acid_importance")
top_aa = absm.mean(1).sort_values(ascending=False).head(5)
print("  Amino acids with the largest mean |attribution| (LIME + SHAP):", ", ".join(f"{a} ({v:.2f})" for a, v in top_aa.items()))
print("  These are model attributions on a pretrained-language-model pipeline, not proof of biological mechanism.")

torch.save(dict(hp=HP, fs=BEST_FS, feature_idx=idxs, scaler_mean=ab["sc"].mean_, scaler_scale=ab["sc"].scale_, state=ab["model"].state_dict()), f"{OUT}/immunogat_best_run0.pt")
shutil.make_archive("immunogat_outputs", "zip", OUT)
print(f"\nAll outputs are in ./{OUT}/  (zip: immunogat_outputs.zip)")
try:
    from google.colab import files; files.download("immunogat_outputs.zip")
except Exception: pass
