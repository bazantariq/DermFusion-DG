"""DermFusion-DG — Kaggle experiment runner (genuine results on Kaggle-hosted public data).

Data (attach as Kaggle inputs):
  ISIC 2019       (andrewmvd/isic-2019)
  MILK10k          (ISIC Challenge 2025 training data)  [optional — runs with 4 domains if absent]
  PAD-UFES-20     (mahdavi1202/skin-cancer)

Domains: ISIC 2019 is split by lesion_id prefix into HAM10000, BCN20000 and ISIC-other, giving
up to five source domains: HAM, BCN, ISIC-other, MILK10k, PAD-UFES-20.
Modalities: dermoscopy, clinical photograph(s), metadata
(no Kaggle-hosted collection carries clinical text, so the text branch is not used here).

Safeguards
  leakage:  lesion/patient-grouped splits; cross-collection near-duplicate removal
            (256-bit dHash, <=10 bits); metadata statistics from training split only;
            test data never used for tuning or stopping.
  overfit:  augmentation, weight decay, dropout, early stopping on a separate grouped
            validation split (patience 4), per-epoch train/validation curves saved for every run.
  underfit: ImageNet-pretrained ConvNeXt-Tiny, up to 20 epochs, one-cycle LR; curves show convergence.

Outputs: /kaggle/working/results/ (summary.json, runs/*.json, curves, manifest_report.json, log.txt)
"""

import os, sys, glob, json, time, math, random, itertools, argparse, traceback
import numpy as np, pandas as pd
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import wilcoxon as scipy_wilcoxon

T0 = time.time()
OUT = "/kaggle/working/results"; CACHE = "/kaggle/working/cache"
os.makedirs(OUT + "/runs", exist_ok=True); os.makedirs(CACHE, exist_ok=True)
LOG = open(OUT + "/log.txt", "a")

def log(*a):
    s = f"[{(time.time()-T0)/60:7.1f} min] " + " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC", "SCC"]
CIDX = {c: i for i, c in enumerate(CLASSES)}
MAL = [CIDX["MEL"], CIDX["BCC"], CIDX["SCC"]]
MODS = ["derm", "clin", "meta"]
SITES = ["head", "neck", "face", "scalp", "ear", "upper", "arm", "hand",
         "lower", "leg", "foot", "anterior", "posterior", "torso",
         "back", "chest", "abdomen", "trunk", "palm", "sole", "genital", "oral", "lateral"]

def find(pattern):
    h = sorted(glob.glob("/kaggle/input/**/" + pattern, recursive=True))
    return h

# ===================================================================================== 1. manifest

def build_manifest():
    rows = []

    # ---- ISIC 2019 ----
    gt = find("ISIC_2019_Training_GroundTruth.csv")
    md = find("ISIC_2019_Training_Metadata*.csv")
    if gt:
        g = pd.read_csv(gt[0])
        m = pd.read_csv(md[0]) if md else pd.DataFrame({"image": g.image})
        d = g.merge(m, on="image", how="left")
        imgs = {os.path.splitext(os.path.basename(p))[0]: p
                for p in glob.glob(os.path.dirname(gt[0]) + "/**/*.jpg", recursive=True)}
        if len(imgs) < 1000:
            imgs = {os.path.splitext(os.path.basename(p))[0]: p for p in find("ISIC_00*.jpg")}
        lab = {"MEL": "MEL", "NV": "NV", "BCC": "BCC", "AK": "AKIEC",
               "BKL": "BKL", "DF": "DF", "VASC": "VASC", "SCC": "SCC"}
        for _, r in d.iterrows():
            raw = max(lab, key=lambda c: r[c]) if max(r[c] for c in lab) > 0 else None
            if raw is None or r["image"] not in imgs:
                continue
            lid = r.get("lesion_id")
            lid = lid if isinstance(lid, str) else None
            dom = ("HAM10000" if lid and lid.startswith("HAM")
                   else ("BCN20000" if lid and lid.startswith("BCN") else "ISIC-other"))
            rows.append(dict(
                domain=dom, group=f"{dom}:{lid or r['image']}", label=lab[raw],
                derm=imgs[r["image"]], clin="",
                age=r.get("age_approx", np.nan), sex=r.get("sex", ""),
                site=r.get("anatom_site_general", ""), fitz=np.nan))
        log("ISIC 2019 rows", len(rows))

    # ---- MILK10k (training split with ground truth) ----
    mg = ([p for p in find("*MILK10k*Training*GroundTruth*.csv")]
          or find("*MILK10k*GroundTruth*.csv"))
    mm = ([p for p in find("*MILK10k*Training*Metadata*.csv")]
          or find("*MILK10k*Metadata*.csv"))
    if mg and mm:
        g = pd.read_csv(mg[0]); m = pd.read_csv(mm[0]); n0 = len(rows)
        cls = [c for c in g.columns if c != "lesion_id"]
        remap = {"SCCKA": "SCC", "AKIEC": "AKIEC", "MEL": "MEL", "NV": "NV",
                 "BCC": "BCC", "BKL": "BKL", "DF": "DF", "VASC": "VASC"}
        imgs = {os.path.splitext(os.path.basename(p))[0]: p
                for p in glob.glob(os.path.dirname(mm[0]) + "/../**/*.jpg", recursive=True)}
        if len(imgs) < 100:
            imgs = {os.path.splitext(os.path.basename(p))[0]: p
                    for p in find("ISIC_*.jpg") if "MILK" in p and "Test" not in p}
        tcol = next(c for c in m.columns if "type" in c.lower())
        for _, r in g.iterrows():
            raw = max(cls, key=lambda c: r[c])
            lab = remap.get(raw)
            if lab is None:
                continue
            sub = m[m.lesion_id == r["lesion_id"]]
            if len(sub) == 0:
                continue
            d_ = [imgs.get(i) for i, t in zip(sub.isic_id, sub[tcol])
                  if "dermo" in str(t).lower() and imgs.get(i)]
            c_ = [imgs.get(i) for i, t in zip(sub.isic_id, sub[tcol])
                  if "clinic" in str(t).lower() and imgs.get(i)]
            if not d_ and not c_:
                continue
            s0 = sub.iloc[0]
            rows.append(dict(
                domain="MILK10k", group="MILK10k:" + r["lesion_id"], label=lab,
                derm=d_[0] if d_ else "",
                clin="|".join(c_[:3]),
                age=s0.get("age_approx", np.nan), sex=s0.get("sex", ""),
                site=s0.get("site", s0.get("anatom_site_general", "")),
                fitz=np.nan))  # MILK10k skin_tone_class is not Fitzpatrick; fairness uses PAD only
        log("MILK10k rows", len(rows) - n0)
    else:
        log("MILK10k NOT FOUND — proceeding with 4 domains")

    # ---- PAD-UFES-20 ----
    pm = ([p for p in find("metadata.csv") if "pad" in p.lower() or "skin-cancer" in p.lower()]
          or find("metadata.csv"))
    if pm:
        m = pd.read_csv(pm[0]); n0 = len(rows)
        imgs = {os.path.basename(p): p
                for p in glob.glob(os.path.dirname(pm[0]) + "/**/*.png", recursive=True)}
        lab = {"ACK": "AKIEC", "BCC": "BCC", "MEL": "MEL", "NEV": "NV", "SCC": "SCC", "SEK": "BKL"}
        for _, r in m.iterrows():
            if r["img_id"] not in imgs or r["diagnostic"] not in lab:
                continue
            dia = np.nanmax([pd.to_numeric(r.get("diameter_1"), errors="coerce"),
                             pd.to_numeric(r.get("diameter_2"), errors="coerce")])
            rows.append(dict(
                domain="PAD-UFES-20", group="PAD:" + str(r["patient_id"]),
                label=lab[r["diagnostic"]], derm="", clin=imgs[r["img_id"]],
                age=r.get("age", np.nan), sex=r.get("gender", ""),
                site=r.get("region", ""), fitz=r.get("fitspatrick", np.nan),
                diam=dia))
        log("PAD-UFES-20 rows", len(rows) - n0)

    df = pd.DataFrame(rows)
    if "diam" not in df:
        df["diam"] = np.nan
    return df

# ===================================================================================== 2. cache + dedup

def _prep(p):
    out = os.path.join(CACHE, str(abs(hash(p))) + ".jpg")
    try:
        if not os.path.exists(out):
            im = Image.open(p).convert("RGB")
            w, h = im.size
            s = 256 / min(w, h)
            im.resize((max(256, round(w * s)), max(256, round(h * s))),
                       Image.BILINEAR).save(out, quality=92)
        g = Image.open(out).convert("L").resize((17, 16), Image.BILINEAR)
        a = np.asarray(g, dtype=np.int16)
        return out, np.packbits((a[:, 1:] > a[:, :-1]).flatten())
    except Exception:
        return "", np.zeros(32, np.uint8)

def cache_and_dedup(df):
    paths = sorted(set(
        [p for p in df.derm if p] +
        [q for c in df.clin for q in c.split("|") if q]))
    log("caching", len(paths), "images at 256 px")
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(_prep, paths))
    cmap = {p: r[0] for p, r in zip(paths, res)}
    hmap = {p: r[1] for p, r in zip(paths, res)}
    df["derm"] = df.derm.map(lambda p: cmap.get(p, "") if p else "")
    df["clin"] = df.clin.map(lambda c: "|".join(
        cmap.get(q, "") for q in c.split("|") if q and cmap.get(q)))
    key = [p for p in df.derm.where(df.derm != "", df.clin.str.split("|").str[0])]
    inv = {v: k for k, v in cmap.items()}
    H = np.stack([hmap.get(inv.get(k, ""), np.zeros(32, np.uint8)) for k in key])

    # cross-domain near-duplicates (keep first domain in a fixed order)
    order = ["HAM10000", "BCN20000", "ISIC-other", "MILK10k", "PAD-UFES-20"]
    df["_o"] = df.domain.map(lambda d: order.index(d) if d in order else len(order))
    df = df.sort_values("_o", kind="stable")
    H = H[df.index.values]
    df = df.reset_index(drop=True)
    drop = set()
    doms = df.domain.values
    for i0 in range(0, len(df), 2048):
        blk = H[i0:i0 + 2048]
        d = np.unpackbits(np.bitwise_xor(blk[:, None, :], H[None, :, :]), axis=2).sum(2)
        for a, b in zip(*np.where(d <= 10)):
            i = i0 + a
            if b < i and doms[b] != doms[i] and H[i].any():
                drop.add(i)
    log("cross-domain near-duplicates removed:", len(drop))
    df = df.drop(index=list(drop)).reset_index(drop=True)
    return df.drop(columns="_o"), len(drop)

# ===================================================================================== 3. torch parts

import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T, timm
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, confusion_matrix

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TF_TR = T.Compose([
    T.RandomResizedCrop(224, scale=(0.6, 1.0)),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(30),
    T.ColorJitter(0.1, 0.1, 0.1, 0.02),
    T.ToTensor(), T.Normalize(MEAN, STD)])
TF_TE = T.Compose([
    T.Resize(256), T.CenterCrop(224),
    T.ToTensor(), T.Normalize(MEAN, STD)])


class Meta:
    def __init__(self, tr):
        self.mu = float(pd.to_numeric(tr.age, errors="coerce").mean())
        self.sd = float(pd.to_numeric(tr.age, errors="coerce").std() or 1)
        dd = pd.to_numeric(tr.diam, errors="coerce")
        self.dmu = float(dd.mean()) if dd.notna().any() else 0.0
        self.dsd = float(dd.std()) if dd.notna().sum() > 1 else 1.0

    dim = 2 + 3 + len(SITES) + 1 + 2 + 2  # = 33

    def __call__(self, r):
        v = []
        age = pd.to_numeric(r.age, errors="coerce")
        v += [0.0, 1.0] if pd.isna(age) else [(age - self.mu) / self.sd, 0.0]
        sx = str(r.sex).lower()
        v += [float(sx.startswith("m")), float(sx.startswith("f")),
              float(not (sx.startswith("m") or sx.startswith("f")))]
        st = str(r.site).lower()
        oh = [float(k in st) for k in SITES]
        v += oh + [float(sum(oh) == 0)]
        fz = pd.to_numeric(r.fitz, errors="coerce")
        v += [0.0, 1.0] if pd.isna(fz) else [(fz - 3.5) / 1.7, 0.0]
        dm = pd.to_numeric(r.diam, errors="coerce")
        v += [0.0, 1.0] if pd.isna(dm) else [(dm - self.dmu) / (self.dsd or 1), 0.0]
        present = not (pd.isna(age) and sum(oh) == 0 and pd.isna(fz)
                       and pd.isna(dm) and sx in ("", "nan", "unknown"))
        return torch.tensor(v, dtype=torch.float32), present


class DS(Dataset):
    def __init__(self, df, meta, doms, train):
        self.df = df.reset_index(drop=True)
        self.m = meta
        self.dom = {d: i for i, d in enumerate(doms)}
        self.tf = TF_TR if train else TF_TE

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        z = torch.zeros(3, 224, 224)
        derm = self.tf(Image.open(r.derm).convert("RGB")) if r.derm else z
        cl = [q for q in str(r.clin).split("|") if q][:3]
        views = [self.tf(Image.open(q).convert("RGB")) for q in cl]
        vm = torch.zeros(3, dtype=torch.bool)
        vm[:len(views)] = True
        clin = torch.stack(views + [z] * (3 - len(views)))
        meta, mp = self.m(r)
        delta = torch.tensor([bool(r.derm), bool(views), mp], dtype=torch.float32)
        return dict(derm=derm, clin=clin, vm=vm, meta=meta, delta=delta,
                    y=CIDX[r.label], dom=self.dom.get(r.domain, 0), i=i)


class MixStyle(nn.Module):
    def __init__(self, p=0.5, a=0.1):
        super().__init__()
        self.p = p
        self.beta = torch.distributions.Beta(a, a)
        self.on = True

    def forward(self, x, dom=None):
        if not (self.training and self.on) or random.random() > self.p or x.size(0) < 2:
            return x
        mu = x.mean([2, 3], keepdim=True).detach()
        sg = (x.var([2, 3], keepdim=True) + 1e-6).sqrt().detach()
        xn = (x - mu) / sg
        lam = self.beta.sample((x.size(0), 1, 1, 1)).to(x.device)
        perm = torch.randperm(x.size(0), device=x.device)
        if dom is not None:
            for i in range(x.size(0)):
                o = (dom != dom[i]).nonzero().flatten()
                if len(o):
                    perm[i] = o[torch.randint(len(o), (1,))]
        return xn * (lam * sg + (1 - lam) * sg[perm]) + lam * mu + (1 - lam) * mu[perm]


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eta):
        ctx.eta = eta
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.eta * g, None


class CNX(nn.Module):
    """ConvNeXt-Tiny with optional MixStyle after early stages."""
    def __init__(self, ms):
        super().__init__()
        self.net = timm.create_model("convnext_tiny", pretrained=True, num_classes=0)
        self.ms = MixStyle() if ms else None
        self.d = self.net.num_features

    def forward(self, x, dom=None):
        x = self.net.stem(x)
        for i, st in enumerate(self.net.stages):
            x = st(x)
            if self.ms is not None and i < 2:
                x = self.ms(x, dom)
        return self.net.forward_head(x, pre_logits=True)


class Model(nn.Module):
    """DermFusion-DG model.
    cfg keys: fusion (dermfusion|early|late), missing (token|zero),
              mixstyle (bool), mods (list of modality names)."""

    def __init__(self, cfg, n_dom):
        super().__init__()
        self.cfg = cfg
        self.mods = cfg["mods"]
        ms = cfg["mixstyle"]
        d = 512

        # Modality encoders
        self.derm = CNX(ms) if "derm" in self.mods else None
        if "derm" in self.mods:
            self.dproj = nn.Sequential(nn.Linear(self.derm.d, 256), nn.GELU(), nn.LayerNorm(256))
        if "clin" in self.mods:
            self.clin = CNX(ms)
            self.gru = nn.GRU(self.clin.d, 128, batch_first=True, bidirectional=True)
            self.att = nn.Linear(256, 1)
        if "meta" in self.mods:
            self.meta = nn.Sequential(
                nn.Linear(Meta.dim, 256), nn.GELU(), nn.LayerNorm(256),
                nn.Dropout(0.1), nn.Linear(256, 256), nn.GELU(), nn.LayerNorm(256))

        # Fusion components
        M = len(MODS)
        self.proj = nn.ModuleList([nn.Sequential(nn.Linear(256, d), nn.LayerNorm(d)) for _ in range(M)])
        self.tok = nn.Parameter(torch.randn(M, d) * 0.02)
        self.pres = nn.Embedding(2 * M, d)
        self.film = nn.Linear(d, 2 * d)
        self.tr = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 8, 4 * d, 0.1, "gelu", batch_first=True, norm_first=True), 4)
        self.g = nn.Linear(d, 1)
        self.norm = nn.LayerNorm(d)
        self.early = nn.Sequential(nn.Linear(256 * M, d), nn.GELU(), nn.LayerNorm(d))
        self.late = nn.ModuleList([nn.Linear(256, 8) for _ in range(M)])

        # Classification and DG heads
        self.head = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 8))
        self.dhead = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, n_dom))
        self.chead = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 128))

    def feats(self, b, delta, dom):
        B = delta.size(0)
        dev = delta.device
        f = [torch.zeros(B, 256, device=dev) for _ in MODS]
        if self.derm is not None:
            k = delta[:, 0] > 0
            if k.any():
                f[0] = f[0].index_put(
                    (k.nonzero().flatten(),),
                    self.dproj(self.derm(b["derm"][k],
                               dom[k] if dom is not None else None)).float())
        if "clin" in self.mods:
            k = delta[:, 1] > 0
            if k.any():
                x = b["clin"][k]; vm = b["vm"][k]; n, V = x.shape[:2]
                h = self.clin(x.flatten(0, 1),
                              dom[k].repeat_interleave(V) if dom is not None else None).view(n, V, -1)
                h, _ = self.gru(h)
                a = self.att(h).squeeze(-1).masked_fill(~vm, -1e4)
                f[1] = f[1].index_put(
                    (k.nonzero().flatten(),),
                    (torch.softmax(a, 1).unsqueeze(-1) * h).sum(1).float())
        if "meta" in self.mods:
            f[2] = self.meta(b["meta"]).float()
        return f

    def forward(self, b, delta, dom=None):
        delta = delta.clone()
        for i, m in enumerate(MODS):
            if m not in self.mods:
                delta[:, i] = 0
        f = self.feats(b, delta, dom if self.training else None)
        M = len(MODS)

        if self.cfg["fusion"] == "late":
            lg = torch.stack([self.late[i](f[i]) for i in range(M)], 1)
            w = delta / delta.sum(1, keepdim=True).clamp(min=1)
            return (lg * w.unsqueeze(-1)).sum(1), None, w

        if self.cfg["fusion"] == "early":
            z = self.early(torch.cat([f[i] * delta[:, i:i + 1] for i in range(M)], 1))
            return self.head(z), z, None

        # dermfusion (default)
        abl = set(self.cfg.get("abl_off", []))
        z = torch.stack([self.proj[i](f[i]) for i in range(M)], 1)
        dm = delta.unsqueeze(-1)
        if self.cfg["missing"] == "token":
            z = (dm * z + (1 - dm) * self.tok.unsqueeze(0)
                 + self.pres(torch.arange(M, device=z.device) * 2 + delta.long()))
        else:
            z = dm * z

        # FiLM conditioning (metadata modulates image tokens)
        if "film" not in abl:
            gam, bet = self.film(z[:, 2]).chunk(2, -1)
            z = torch.cat([z[:, :2] * (1 + gam.unsqueeze(1)) + bet.unsqueeze(1), z[:, 2:]], 1)
        # Cross-modal transformer
        if "transformer" not in abl:
            z = self.tr(z)
        # Gated attention pooling
        if "gate" not in abl:
            g = self.g(z).squeeze(-1)
            if self.cfg["missing"] == "token":
                g = g.masked_fill(delta == 0, -1e4)
            a = torch.softmax(g, 1)
            zz = self.norm((a.unsqueeze(-1) * z).sum(1))
        else:
            # mean pooling fallback when gate is ablated
            zz = self.norm(z.mean(1))
            a = None
        return self.head(zz), zz, a


def mdrop(delta, p):
    if p <= 0:
        return delta
    k = (torch.rand_like(delta) > p).float() * delta
    none = k.sum(1) == 0
    for i in none.nonzero().flatten():
        av = delta[i].nonzero().flatten()
        if len(av):
            k[i, av[torch.randint(len(av), (1,))]] = 1
    return k


def coral(z, dom):
    ds = [d for d in dom.unique() if (dom == d).sum() >= 4]
    if len(ds) < 2:
        return z.new_zeros(())
    C = {}
    for d in ds:
        x = z[dom == d].float()
        x = x - x.mean(0, keepdim=True)
        C[int(d)] = x.T @ x / (x.size(0) - 1)
    pr = list(itertools.combinations(C, 2))
    D = z.size(1)
    return sum(((C[a] - C[b]) ** 2).sum() / (4 * D * D) for a, b in pr) / len(pr)


def supcon(f, y, tau=0.1):
    f = F.normalize(f.float(), dim=-1)
    sim = f @ f.T / tau
    B = f.size(0)
    eye = torch.eye(B, dtype=torch.bool, device=f.device)
    sim = sim.masked_fill(eye, -1e4)
    pos = (y[:, None] == y[None, :]) & ~eye
    lp = sim - torch.logsumexp(sim, 1, keepdim=True)
    n = pos.sum(1)
    v = n > 0
    return -((lp * pos).sum(1)[v] / n[v]).mean() if v.any() else f.new_zeros(())


# ===================================================================================== 4. metrics

def present_f1(y, p):
    return f1_score(y, p.argmax(1), average="macro", labels=sorted(set(y)), zero_division=0)

def ece_fn(y, p, B=15):
    c = p.max(1); a = (p.argmax(1) == y).astype(float); e = 0.0; bins = []
    for lo, hi in zip(np.linspace(0, 1, B + 1)[:-1], np.linspace(0, 1, B + 1)[1:]):
        m = (c > lo) & (c <= hi)
        if m.any():
            e += m.mean() * abs(a[m].mean() - c[m].mean())
        bins.append([float((lo + hi) / 2), float(a[m].mean()) if m.any() else None, int(m.sum())])
    return float(e), bins

def metrics(y, p, fitz=None):
    out = dict(n=int(len(y)),
               macro_f1=float(present_f1(y, p)),
               bacc=float(balanced_accuracy_score(y, p.argmax(1))))
    auc = []
    for c in sorted(set(y)):
        yc = (y == c).astype(int)
        if 0 < yc.sum() < len(yc):
            auc.append(roc_auc_score(yc, p[:, c]))
    out["auc"] = float(np.mean(auc)) if auc else None
    out["ece"], out["reliability"] = ece_fn(y, p)
    out["brier"] = float(((p - np.eye(8)[y]) ** 2).sum(1).mean())
    yb = np.isin(y, MAL).astype(int)
    pm = p[:, MAL].sum(1)
    out["mal_auc"] = float(roc_auc_score(yb, pm)) if 0 < yb.sum() < len(yb) else None
    out["confusion"] = confusion_matrix(y, p.argmax(1), labels=list(range(8))).tolist()
    out["per_class_f1"] = f1_score(y, p.argmax(1), average=None,
                                    labels=list(range(8)), zero_division=0).tolist()
    out["support"] = np.bincount(y, minlength=8).tolist()
    if fitz is not None:
        fz = pd.to_numeric(pd.Series(fitz), errors="coerce").values
        grp = {}
        for name, sel in [("I-II", (fz >= 1) & (fz <= 2)),
                           ("III-IV", (fz >= 3) & (fz <= 4)),
                           ("V-VI", (fz >= 5) & (fz <= 6))]:
            if sel.sum() >= 15 and len(set(y[sel])) > 1:
                ybs = yb[sel]
                grp[name] = dict(
                    n=int(sel.sum()),
                    macro_f1=float(present_f1(y[sel], p[sel])),
                    mal_auc=float(roc_auc_score(ybs, pm[sel])) if 0 < ybs.sum() < len(ybs) else None)
        out["fitz"] = grp
    return out

def boot_ci(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        v.append(present_f1(y[i], p[i]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

def paired(y, pa, pb, n=2000, seed=0):
    rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(present_f1(y[i], pa[i]) - present_f1(y[i], pb[i]))
    d = np.array(d)
    return dict(diff=float(present_f1(y, pa) - present_f1(y, pb)),
                ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                p=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))


# ===================================================================================== 5. train / eval

VARIANTS = {
    # --- full model and baselines ---
    "dermfusion_dg": dict(fusion="dermfusion", missing="token", mixstyle=True,
                          dg=True, mdrop=0.3, mods=MODS),
    "no_dg":         dict(fusion="dermfusion", missing="token", mixstyle=False,
                          dg=False, mdrop=0.3, mods=MODS),
    "impute_zero":   dict(fusion="dermfusion", missing="zero", mixstyle=True,
                          dg=True, mdrop=0.0, mods=MODS),
    "early_fusion":  dict(fusion="early", missing="zero", mixstyle=False,
                          dg=False, mdrop=0.0, mods=MODS),
    "late_fusion":   dict(fusion="late", missing="zero", mixstyle=False,
                          dg=False, mdrop=0.0, mods=MODS),
    "image_only":    dict(fusion="early", missing="zero", mixstyle=False,
                          dg=False, mdrop=0.0, mods=["derm", "clin"]),
    # --- ablation variants (remove one DG component at a time from full model) ---
    "abl_no_mixstyle":    dict(fusion="dermfusion", missing="token", mixstyle=False,
                               dg=True, mdrop=0.3, mods=MODS,
                               abl_off=["mixstyle"]),
    "abl_no_adv":         dict(fusion="dermfusion", missing="token", mixstyle=True,
                               dg=True, mdrop=0.3, mods=MODS,
                               abl_off=["adv"]),
    "abl_no_coral":       dict(fusion="dermfusion", missing="token", mixstyle=True,
                               dg=True, mdrop=0.3, mods=MODS,
                               abl_off=["coral"]),
    "abl_no_supcon":      dict(fusion="dermfusion", missing="token", mixstyle=True,
                               dg=True, mdrop=0.3, mods=MODS,
                               abl_off=["supcon"]),
    "abl_no_film":        dict(fusion="dermfusion", missing="token", mixstyle=True,
                               dg=True, mdrop=0.3, mods=MODS,
                               abl_off=["film"]),
    "abl_no_transformer": dict(fusion="dermfusion", missing="token", mixstyle=True,
                               dg=True, mdrop=0.3, mods=MODS,
                               abl_off=["transformer"]),
    "abl_no_gate":        dict(fusion="dermfusion", missing="token", mixstyle=True,
                               dg=True, mdrop=0.3, mods=MODS,
                               abl_off=["gate"]),
    "abl_no_mdrop":       dict(fusion="dermfusion", missing="token", mixstyle=True,
                               dg=True, mdrop=0.0, mods=MODS,
                               abl_off=["mdrop"]),
}

def loader(df, meta, doms, train, bs, n_samples=None):
    ds = DS(df, meta, doms, train)
    if train:
        cnt = df.domain.value_counts()
        w = df.domain.map(lambda d: 1.0 / cnt[d]).values
        smp = WeightedRandomSampler(torch.tensor(w, dtype=torch.double),
                                     num_samples=n_samples or len(df), replacement=True)
        return DataLoader(ds, bs, sampler=smp, num_workers=4,
                          drop_last=True, pin_memory=True, persistent_workers=True)
    return DataLoader(ds, 64, shuffle=False, num_workers=4, pin_memory=True)

@torch.no_grad()
def predict(model, dl, mask=None, mc=0):
    model.eval()
    P, Y, PM = [], [], []
    for b in dl:
        b = {k: v.to(DEV, non_blocking=True) for k, v in b.items()}
        d = b["delta"] if mask is None else b["delta"] * mask.to(DEV)
        keep = d.sum(1) > 0
        with torch.autocast("cuda", enabled=DEV == "cuda"):
            lg, _, _ = model(b, d)
        P.append(torch.softmax(lg.float(), 1)[keep].cpu())
        Y.append(b["y"][keep].cpu())
        if mc:
            for m in model.modules():
                if isinstance(m, nn.Dropout):
                    m.train()
            with torch.autocast("cuda", enabled=DEV == "cuda"):
                pm = torch.stack([torch.softmax(model(b, d)[0].float(), 1)
                                  for _ in range(mc)]).mean(0)
            model.eval()
            PM.append(pm[keep].cpu())
    return (torch.cat(P).numpy(), torch.cat(Y).numpy(),
            torch.cat(PM).numpy() if mc else None, None)

def train_eval(name, cfg, tr, va, te, doms, seed, tag,
               epochs=20, patience=4, bs=48, per_epoch=12000,
               stress=False, mc=0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    meta = Meta(tr)
    model = Model(cfg, len(doms)).to(DEV)
    bb = [p for n, p in model.named_parameters() if ".net." in n]
    rest = [p for n, p in model.named_parameters() if ".net." not in n]
    opt = torch.optim.AdamW([{"params": bb, "lr": 2e-5},
                              {"params": rest, "lr": 1e-4}], weight_decay=0.05)
    dl_tr = loader(tr, meta, doms, True, bs, min(per_epoch, max(len(tr), 4000)))
    dl_va = loader(va, meta, doms, False, bs)
    steps = epochs * len(dl_tr)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-5, 1e-4],
                                               total_steps=steps, pct_start=0.1)
    cnt = np.bincount(tr.label.map(CIDX).values, minlength=8)
    wc = torch.tensor(cnt.sum() / (8 * np.maximum(cnt, 1)),
                       dtype=torch.float32, device=DEV)
    wc = wc / wc.mean()
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    best, bad, curves, step = -1, 0, [], 0
    ck = f"/kaggle/working/ck_{tag}.pt"

    for ep in range(epochs):
        model.train()
        tl, tp, ty = 0.0, [], []
        for b in dl_tr:
            b = {k: v.to(DEV, non_blocking=True) for k, v in b.items()}
            d = mdrop(b["delta"], cfg["mdrop"])
            eta = 2 / (1 + math.exp(-10 * step / steps)) - 1
            abl = set(cfg.get("abl_off", []))
            with torch.autocast("cuda", enabled=DEV == "cuda"):
                lg, z, _ = model(b, d, b["dom"])
                L = F.cross_entropy(lg.float(), b["y"], weight=wc)
                if cfg["dg"] and z is not None:
                    L_adv = (0.1 * F.cross_entropy(
                        model.dhead(GRL.apply(z, eta)).float(), b["dom"])
                        if "adv" not in abl else 0.0)
                    L_coral = (1.0 * coral(z, b["dom"])
                        if "coral" not in abl else 0.0)
                    L_supcon = (0.1 * supcon(model.chead(z), b["y"])
                        if "supcon" not in abl else 0.0)
                    L = L + L_adv + L_coral + L_supcon
            opt.zero_grad(set_to_none=True)
            scaler.scale(L).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sch.step()
            step += 1
            tl += float(L) / len(dl_tr)
            tp.append(lg.detach().float().argmax(1).cpu())
            ty.append(b["y"].cpu())

        tf1 = f1_score(torch.cat(ty), torch.cat(tp), average="macro", zero_division=0)
        pv, yv, _, _ = predict(model, dl_va)
        vf1 = present_f1(yv, pv)
        vl = float(F.cross_entropy(
            torch.log(torch.tensor(pv).clamp_min(1e-8)), torch.tensor(yv)))
        curves.append(dict(epoch=ep + 1, train_loss=tl, train_macro_f1=float(tf1),
                           val_loss=vl, val_macro_f1=float(vf1)))
        log(f"{tag} ep{ep+1} train_loss={tl:.3f} train_F1={tf1:.3f} "
            f"val_loss={vl:.3f} val_F1={vf1:.3f}")

        if vf1 > best + 1e-4:
            best, bad = vf1, 0
            torch.save(model.state_dict(), ck)
        else:
            bad += 1
            if bad >= patience:
                log(f"{tag} early stop at epoch {ep+1} (best val F1 {best:.3f})")
                break

    model.load_state_dict(torch.load(ck, weights_only=True))
    res = dict(variant=name, tag=tag, seed=seed, curves=curves,
               best_val_f1=best,
               best_epoch=int(np.argmax([c["val_macro_f1"] for c in curves]) + 1),
               n_train=len(tr), n_val=len(va), n_test=len(te))

    dl_te = loader(te, meta, doms, False, bs)
    p, y, pmc, _ = predict(model, dl_te, mc=mc)
    res["test"] = metrics(y, p, te.fitz.values)

    if mc:
        res["test"]["mc_ece"] = ece_fn(y, pmc)[0]
        H = -(pmc * np.log(np.clip(pmc, 1e-12, 1))).sum(1)
        err = (pmc.argmax(1) != y).astype(int)
        if 0 < err.sum() < len(err):
            res["test"]["entropy_mean"] = float(H.mean())
            res["test"]["entropy_error_auc"] = float(roc_auc_score(err, H))
            res["test"]["entropy_correct"] = float(H[err == 0].mean())
            res["test"]["entropy_wrong"] = float(H[err == 1].mean())

    np.save(f"{OUT}/runs/{tag}_probs.npy", p.astype(np.float16))
    np.save(f"{OUT}/runs/{tag}_y.npy", y.astype(np.int8))

    if stress:
        res["stress"] = {}
        for k in (1, 2):
            for combo in itertools.combinations(range(3), k):
                mk = torch.ones(3)
                mk[list(combo)] = 0
                ps, ys, _, _ = predict(model, dl_te, mask=mk)
                res["stress"]["-" + "+".join(MODS[i] for i in combo)] = dict(
                    n=int(len(ys)),
                    macro_f1=float(present_f1(ys, ps)) if len(ys) else None)

    json.dump(res, open(f"{OUT}/runs/{tag}.json", "w"))
    del model; torch.cuda.empty_cache()
    if os.path.exists(ck):
        os.remove(ck)
    return res


# ===================================================================================== 6. experiment plan

def verify_no_leakage(train, val, test, label=""):
    """Assert zero patient/group overlap between train/val/test sets."""
    tr_g, va_g, te_g = set(train.group), set(val.group), set(test.group)
    overlap_tr_te = tr_g & te_g
    overlap_va_te = va_g & te_g
    overlap_tr_va = tr_g & va_g
    assert not overlap_tr_te, f"{label} LEAKAGE: {len(overlap_tr_te)} groups in train∩test"
    assert not overlap_va_te, f"{label} LEAKAGE: {len(overlap_va_te)} groups in val∩test"
    assert not overlap_tr_va, f"{label} LEAKAGE: {len(overlap_tr_va)} groups in train∩val"
    # Also verify no image-path overlap
    if "derm" in train.columns:
        tr_imgs = set(train.derm[train.derm != ""].values)
        te_imgs = set(test.derm[test.derm != ""].values)
        va_imgs = set(val.derm[val.derm != ""].values)
        assert not (tr_imgs & te_imgs), f"{label} IMAGE LEAKAGE: derm images in train∩test"
        assert not (va_imgs & te_imgs), f"{label} IMAGE LEAKAGE: derm images in val∩test"
    log(f"  leakage check PASSED {label}: train={len(train)} val={len(val)} test={len(test)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--budget_h", type=float, default=11.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--n_folds", type=int, default=5)
    a, _ = ap.parse_known_args()

    log("device", DEV,
        torch.cuda.get_device_name(0) if DEV == "cuda" else "",
        "torch", torch.__version__, "timm", timm.__version__)

    man = OUT + "/manifest.csv"
    if os.path.exists(man):
        df = pd.read_csv(man, keep_default_na=False, na_values=[""])
        df["derm"] = df.derm.fillna("")
        df["clin"] = df.clin.fillna("")
    else:
        df = build_manifest()
        df, ndup = cache_and_dedup(df)
        df.to_csv(man, index=False)
        rep = dict(
            rows=len(df), removed_near_duplicates=int(ndup),
            by_domain_class=df.groupby(["domain", "label"]).size().unstack(
                fill_value=0).to_dict(orient="index"),
            modality=df.assign(D=df.derm != "", C=df.clin != "").groupby(
                "domain")[["D", "C"]].mean().round(3).to_dict(orient="index"),
            groups=df.groupby("domain").group.nunique().to_dict())
        json.dump(rep, open(OUT + "/manifest_report.json", "w"),
                  indent=1, default=str)
        log("manifest", json.dumps(rep, default=str)[:1500])

    df["derm"] = df.derm.fillna("")
    df["clin"] = df.clin.fillna("")

    # Determine available domains dynamically
    all_doms = ["HAM10000", "BCN20000", "ISIC-other", "MILK10k", "PAD-UFES-20"]
    doms = [d for d in all_doms if d in df.domain.unique()]
    log("active domains:", doms)

    if a.smoke:
        df = df.groupby("domain", group_keys=False).apply(
            lambda g: g.sample(min(len(g), 120), random_state=0)).reset_index(drop=True)

    # ========================================================================
    # P1: 5-fold stratified patient-grouped cross-validation
    # ========================================================================
    K = a.n_folds
    sgk = StratifiedGroupKFold(K, shuffle=True, random_state=0)
    folds = list(sgk.split(df, df.label, df.group))
    log(f"P1: {K}-fold stratified patient-grouped CV")

    # Baselines + ablation variants for P1
    P1_baselines = ["dermfusion_dg", "no_dg", "impute_zero",
                     "early_fusion", "late_fusion", "image_only"]
    P1_ablations = ["abl_no_mixstyle", "abl_no_adv", "abl_no_coral",
                     "abl_no_supcon", "abl_no_film", "abl_no_transformer",
                     "abl_no_gate", "abl_no_mdrop"]

    E = dict(epochs=2, per_epoch=256) if a.smoke else {}
    plan = []

    # P1: each fold × each variant × each seed
    for fold_idx in range(K):
        for s in a.seeds:
            for v in P1_baselines + P1_ablations:
                plan.append(("P1", v, s, None, fold_idx))

    # P2: leave-one-dataset-out (uses full data, single split per held-out domain)
    for h in doms:
        for v in ["dermfusion_dg", "no_dg", "impute_zero"]:
            plan.append(("P2", v, 0, h, None))

    summary = json.load(open(OUT + "/summary.json")) if os.path.exists(OUT + "/summary.json") else {}
    for prot, v, s, h, fold_idx in plan:
        if prot == "P1":
            tag = f"P1_f{fold_idx}_{v}_s{s}"
        else:
            tag = f"{prot}_{v}_s{s}" + (f"_{h}" if h else "")
        if tag in summary:
            continue
        if (time.time() - T0) / 3600 > a.budget_h:
            log("time budget reached; stopping before", tag)
            break
        try:
            if prot == "P1":
                pool_i, te_i = folds[fold_idx]
                pool = df.iloc[pool_i].reset_index(drop=True)
                te = df.iloc[te_i].reset_index(drop=True)
                # Split pool into train / val (patient-grouped)
                sg2 = StratifiedGroupKFold(max(4, K - 1), shuffle=True, random_state=s + 1)
                a_i, v_i = next(sg2.split(pool, pool.label, pool.group))
                tr = pool.iloc[a_i].reset_index(drop=True)
                va = pool.iloc[v_i].reset_index(drop=True)
                verify_no_leakage(tr, va, te, label=f"P1-fold{fold_idx}-s{s}")
            else:
                src = df[df.domain != h].reset_index(drop=True)
                te = df[df.domain == h].reset_index(drop=True)
                i_, j_ = next(StratifiedGroupKFold(9, shuffle=True,
                              random_state=1).split(src, src.label, src.group))
                tr, va = src.iloc[i_].reset_index(drop=True), src.iloc[j_].reset_index(drop=True)
                verify_no_leakage(tr, va, te, label=f"P2-{h}")
            d_used = [d for d in doms if d in set(tr.domain)]
            # Only run stress test on the full model in fold 0
            do_stress = (prot == "P1" and v == "dermfusion_dg" and fold_idx == 0)
            do_mc = (10 if v in ("dermfusion_dg", "no_dg") and prot == "P1" and fold_idx == 0 else 0)
            r = train_eval(v, VARIANTS[v], tr, va, te, d_used, s, tag,
                           stress=do_stress, mc=do_mc, **E)
            summary[tag] = {
                k: r[k] for k in ("variant", "seed", "best_val_f1", "best_epoch",
                                   "n_train", "n_val", "n_test")
            } | {
                "test": {k: r["test"][k] for k in r["test"]
                         if k not in ("reliability", "confusion")}
            }
            summary[tag]["heldout"] = h
            summary[tag]["fold"] = fold_idx
            json.dump(summary, open(OUT + "/summary.json", "w"), indent=1)
            log("DONE", tag, "test macro F1 = %.4f" % r["test"]["macro_f1"])
        except Exception as e:
            log("FAILED", tag, repr(e))
            log(traceback.format_exc()[-1500:])

    # ========================================================================
    # Statistical tests
    # ========================================================================
    try:
        stats = {}

        # 1) Collect per-fold macro F1 for Wilcoxon signed-rank test
        fold_scores = {}
        for v in P1_baselines + P1_ablations:
            scores = []
            for fi in range(K):
                tag = f"P1_f{fi}_{v}_s{a.seeds[0]}"
                if tag in summary and "test" in summary[tag]:
                    scores.append(summary[tag]["test"]["macro_f1"])
            if scores:
                fold_scores[v] = scores

        # Wilcoxon signed-rank: full model vs each other variant
        if "dermfusion_dg" in fold_scores and len(fold_scores["dermfusion_dg"]) >= K:
            full_scores = fold_scores["dermfusion_dg"]
            stats["fold_scores"] = fold_scores
            stats["wilcoxon"] = {}
            for v, vs in fold_scores.items():
                if v == "dermfusion_dg":
                    continue
                if len(vs) == len(full_scores) and len(vs) >= 5:
                    try:
                        stat, p = scipy_wilcoxon(full_scores, vs, alternative="greater")
                        stats["wilcoxon"][v] = dict(
                            statistic=float(stat), p_value=float(p),
                            full_mean=float(np.mean(full_scores)),
                            other_mean=float(np.mean(vs)),
                            diff_mean=float(np.mean(np.array(full_scores) - np.array(vs))))
                    except Exception as e:
                        stats["wilcoxon"][v] = dict(error=repr(e))

        # 2) Bootstrap CI on fold-0 test predictions (backward compatible)
        y_files = sorted(glob.glob(f"{OUT}/runs/P1_f0_dermfusion_dg_s*_y.npy"))
        if y_files:
            y = np.load(y_files[0]).astype(int)
            def avgp(v):
                ps = [np.load(f).astype(np.float32)
                      for f in sorted(glob.glob(f"{OUT}/runs/P1_f0_{v}_s*_probs.npy"))]
                return np.mean(ps, 0) if ps else None
            pf = avgp("dermfusion_dg")
            if pf is not None:
                stats["bootstrap_ci"] = boot_ci(y, pf)
                stats["paired_bootstrap"] = {}
                for v in P1_baselines[1:]:
                    pb = avgp(v)
                    if pb is not None and len(pb) == len(y):
                        stats["paired_bootstrap"][v] = paired(y, pf, pb)

        # 3) CV summary: mean ± std across folds for each variant
        cv_summary = {}
        for v, scores in fold_scores.items():
            cv_summary[v] = dict(
                mean=float(np.mean(scores)),
                std=float(np.std(scores, ddof=1 if len(scores) > 1 else 0)),
                per_fold=scores,
                n_folds=len(scores))
        stats["cv_summary"] = cv_summary

        json.dump(stats, open(OUT + "/stats.json", "w"), indent=1)
        log("stats", json.dumps(stats, default=str)[:2000])
    except Exception as e:
        log("stats failed", repr(e))

    log("ALL DONE")


if __name__ == "__main__":
    main()
