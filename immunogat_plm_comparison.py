import os, sys, subprocess, time, io, pickle, random, warnings, glob, copy, math, json, shutil, gc
warnings.filterwarnings("ignore")

def _pip(p): subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", p],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for _m, _p in [("transformers", "transformers"), ("sentencepiece", "sentencepiece"), ("protobuf", "protobuf")]:
    try: __import__(_m)
    except ImportError: _pip(_p)

import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LassoCV, Lasso
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, cohen_kappa_score, matthews_corrcoef, confusion_matrix, log_loss)

CSV_PATH  = "Balanced_Immunogenic_Peptide_dataset.csv"
PLMS = [("ProtT5-XL", "Rostlab/prot_t5_xl_half_uniref50-enc", "t5",      "fp16"),
        ("ProtBERT",  "Rostlab/prot_bert",                   "bert",    "fp16"),
        ("Ankh-base", "ElnaggarLab/ankh-base",               "ankh",    "fp32"),
        ("ProstT5",   "Rostlab/ProstT5",                     "prostt5", "fp16")]
LLM_NAME  = "Qwen/Qwen2.5-1.5B-Instruct"
FS_LIST   = ["mRMR", "LASSO", "LLM"]
RUNS, EPOCHS, PATIENCE, SEED = 10, 100, 7, 42
K_FEATS, LLM_POOL = 64, 300
HP = dict(d=96, heads=2, layers=4, drop=0.24544, knn=16, gamma0=1.06168, lr=0.00358, wd=0.00735, ls=0.05059,
          fdrop=0.00481, noise=0.19575, ema=0.90216, mixup=0.0, rdrop=0.5, batch=32)
OUT = "immunogat_plm_outputs"
FAST = bool(os.environ.get("PEP_FAST"))
if FAST: RUNS, EPOCHS = 2, 3
MOCK = bool(os.environ.get("PEP_MOCK") or FAST)
os.makedirs(OUT, exist_ok=True)
FS_COL = {"mRMR": "#0077B6", "LASSO": "#00A878", "LLM": "#E4003A"}
plt.rcParams.update({"font.size": 18, "axes.labelsize": 20, "axes.titlesize": 20, "legend.fontsize": 16,
                     "xtick.labelsize": 16, "ytick.labelsize": 16, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 1.8, "xtick.major.width": 1.8,
                     "ytick.major.width": 1.8, "savefig.bbox": "tight"})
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


RARE = str.maketrans({c: "X" for c in "UZOB"})
def _prep(seq, fam):
    s = seq.translate(RARE)
    if fam in ("t5", "bert", "prostt5"): s = " ".join(s)
    if fam == "prostt5": s = "<AA2fold> " + s
    return s

def load_plm(hf, fam, dt):
    from transformers import AutoTokenizer, T5EncoderModel, T5Tokenizer, BertModel, BertTokenizer
    kw = dict(torch_dtype=torch.float16) if (dt == "fp16" and dev.type == "cuda") else {}
    if fam in ("t5", "prostt5"):
        tok = T5Tokenizer.from_pretrained(hf, do_lower_case=False); mdl = T5EncoderModel.from_pretrained(hf, **kw)
    elif fam == "bert":
        tok = BertTokenizer.from_pretrained(hf, do_lower_case=False); mdl = BertModel.from_pretrained(hf, **kw)
    else:
        tok = AutoTokenizer.from_pretrained(hf); mdl = T5EncoderModel.from_pretrained(hf, **kw)
    return tok, mdl.to(dev).eval()

def embed_plm(name, hf, fam, dt, seq_list, bs=16):
    """Mean-pooled embedding over residue positions only (special / prefix tokens removed)."""
    if MOCK:
        r = np.random.RandomState(abs(hash(name)) % 2**31); R = r.randn(21, 96 + 32 * len(name) % 160)
        aa = "ACDEFGHIKLMNPQRSTVWY"
        return np.array([np.array([s.count(a) / max(len(s), 1) for a in aa] + [len(s) / 25]) @ R for s in seq_list], dtype=np.float32)
    tok, mdl = load_plm(hf, fam, dt); out = []
    start = 1 if fam in ("bert", "prostt5") else 0
    with torch.no_grad():
        for i in range(0, len(seq_list), bs):
            chunk = list(seq_list[i:i + bs])
            if fam == "ankh":
                enc = tok.batch_encode_plus([list(s.translate(RARE)) for s in chunk], add_special_tokens=True,
                                            padding=True, is_split_into_words=True, return_tensors="pt")
            else:
                enc = tok([_prep(s, fam) for s in chunk], add_special_tokens=True, padding="longest", return_tensors="pt")
            enc = {k: v.to(dev) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
            h = mdl(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state.float()
            n = enc["attention_mask"].sum(1); pos = torch.arange(h.size(1), device=dev).unsqueeze(0)
            m = ((pos >= start) & (pos < (n - 1).unsqueeze(1))).float()
            e = (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
            out.append(torch.nan_to_num(e).cpu().numpy())
    del tok, mdl; gc.collect(); torch.cuda.empty_cache()
    return np.vstack(out).astype(np.float32)

CUR = dict(tag='plm')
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
            u = (f"Task: binary classification (1 = immunogenic, 0 = non-immunogenic) from protein-language-model embedding dimensions.\n"
                 f"Candidate feature: {CUR['tag']}_dim_{j}\n"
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

ms = METS + ["Time_s", "Size_KB", "Epochs"]
records, summ_rows = [], []
for name, hf, fam, dt in PLMS:
    CUR["tag"] = name.lower().replace("-", "")
    cache = f"emb_{name}_{len(seqs)}.npy"
    if os.path.exists(cache) and not MOCK: X = np.load(cache)
    else:
        t0 = time.time(); X = embed_plm(name, hf, fam, dt, seqs)
        if not MOCK: np.save(cache, X)
        print(f"\n[{name}] extraction took {time.time()-t0:.0f}s")
    print(f"\n################ {name} ({hf}) : embedding {X.shape} ################")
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
            records.append(dict(PLM=name, FeatureSel=fs, Run=run + 1, **m))
            print(f"  {name:<9} run {run+1:>2}/{RUNS} {fs:<6} ep={m['Epochs']:>3}  Acc={m['Acc']:.3f} F1={m['F1']:.3f} "
                  f"AUC={m['AUC']:.3f} MCC={m['MCC']:.3f} Loss={m['Loss']:.3f}")
    _LM.clear(); torch.cuda.empty_cache()
    pd.DataFrame(records).to_csv(f"{OUT}/immunogat_plm_runs.csv", index=False)

res = pd.DataFrame(records); res.to_csv(f"{OUT}/immunogat_plm_runs.csv", index=False)
g = res.groupby(["PLM", "FeatureSel"])[ms]; mean, std = g.mean(), g.std()
order = pd.MultiIndex.from_product([[p[0] for p in PLMS], FS_LIST], names=["PLM", "FeatureSel"])
mean, std = mean.loc[order], std.loc[order]
summary = pd.DataFrame({m: [f"{a:.4f} +- {b:.4f}" if m not in ("Time_s", "Size_KB", "Epochs") else f"{a:.1f} +- {b:.1f}"
                            for a, b in zip(mean[m], std[m])] for m in ms}, index=order)
summary.to_csv(f"{OUT}/immunogat_plm_summary_mean_std.csv")
pd.set_option("display.width", 320, "display.max_columns", 40)
print(f"\n########## TEST RESULTS: mean +- SD over {RUNS} runs, every PLM x feature-selection pair ##########")
print(summary.to_string())
best = mean["MCC"].idxmax()
print("\n" + "=" * 80 + f"\nBEST PLM + FEATURE SELECTION: {best[0]} + {best[1]}   (Acc {mean.loc[best,'Acc']:.4f}, "
      f"F1 {mean.loc[best,'F1']:.4f}, AUC {mean.loc[best,'AUC']:.4f}, MCC {mean.loc[best,'MCC']:.4f}, Loss {mean.loc[best,'Loss']:.4f})\n" + "=" * 80)
for p_ in [p[0] for p in PLMS]:
    b_ = mean.loc[p_]["MCC"].idxmax(); print(f"  best selector for {p_:<10}: {b_:<6} (MCC {mean.loc[(p_, b_), 'MCC']:.4f}, Acc {mean.loc[(p_, b_), 'Acc']:.4f})")

fig, axs = plt.subplots(1, 4, figsize=(30, 7)); names = [p[0] for p in PLMS]; w = 0.26
for ax, met, lab in zip(axs, ["Acc", "F1", "AUC", "MCC"], ["Accuracy", "F1-score", "AUC", "MCC"]):
    for k, fs in enumerate(FS_LIST):
        mu = [mean.loc[(n, fs), met] for n in names]; sd_ = [std.loc[(n, fs), met] for n in names]
        ax.bar(np.arange(len(names)) + (k - 1) * w, mu, w * 0.92, yerr=sd_, color=FS_COL[fs], label=fs, capsize=4, error_kw=dict(lw=1.6))
    ax.set_xticks(np.arange(len(names))); ax.set_xticklabels(names, rotation=20); ax.set_ylabel(lab + f" (mean $\\pm$ SD, {RUNS} runs)")
    lo = float(min(mean[met])) - 0.12; ax.set_ylim(max(0, lo), min(1.0, float(max(mean[met])) + 0.08))
axs[0].legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.16))
plt.tight_layout(); save_fig(fig, "fig_plm_comparison")

shutil.make_archive("immunogat_plm_outputs", "zip", OUT)
print(f"\nAll outputs are in ./{OUT}/  (zip: immunogat_plm_outputs.zip)")
try:
    from google.colab import files; files.download("immunogat_plm_outputs.zip")
except Exception: pass
