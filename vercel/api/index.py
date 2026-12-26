"""
MS-Transformer — adaptateur Vercel : API de scoring du détecteur retenu.

Pourquoi ce fichier existe
--------------------------
Vercel exécute des fonctions serverless : son constructeur Python attend un
point d'entrée exportant `app` (ASGI/WSGI) — c'est ce qui manquait à
l'interface Streamlit de la racine (`PYTHON_ENTRYPOINT_NOT_FOUND`). Streamlit
est un serveur persistant avec WebSocket : il ne peut pas tourner en
fonction serverless, et une variable `app` bidon dans app.py ferait passer
le build au vert sans rendre l'interface accessible.

Ce module expose donc le DÉTECTEUR RETENU (gradient boosting sur les 77
colonnes réseau — AUROC 0,9668 au point de fonctionnement publié) derrière
une API FastAPI, avec EXACTEMENT le même prétraitement que `app.py`
(étiquettes → largeur → scaler → statistiques d'entraînement →
predict_proba). Les deux autres modes de l'interface (MS-Transformer,
one-class) exigent torch et des artefacts absents du dépôt : ils ne sont
pas rejoués ici. Leurs chiffres publiés restent dans `public/results/`,
lus par la page d'accueil.

Déploiement : dossier racine du projet Vercel = `vercel/` (dashboard →
Settings → General → Root Directory). Voir vercel/README.md.
"""
from __future__ import annotations

import io
import json
import zlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles

# ── Chemins ────────────────────────────────────────────────────────────
# Sur Vercel, le répertoire de travail est la racine du projet (vercel/) ;
# en local, on résout par rapport à ce fichier pour être indépendant du cwd.
BASE = Path(__file__).resolve().parent.parent
MODELS = BASE / "models"
RESULTS = BASE / "public" / "results"

# Les fonctions Vercel plafonnent la taille des requêtes (~4,5 Mo). Un CSV de
# 102 colonnes tient ~1,9 Ko par flux : 2 000 flux ≈ 3,9 Mo. Le plafond de
# lignes et celui de corps sont tous deux appliqués — le plus restrictif
# l'emporte, et c'est en pratique la taille du corps qui borne le lot (~2 000
# flux selon la largeur des nombres). L'interface Streamlit plafonne à 50 000
# flux ; le script verifier_lot.py note un fichier entier, sans plafond.
MAX_ROWS = 2_000
MAX_BODY = 4 * 1024 * 1024
# Plafond APRES décompression gzip : une page envoyée avec `Content-Encoding:
# gzip` passe la barrière des 4,5 Mo des fonctions Vercel, puis on borne ici
# le nombre d'octets réellement décodés — sans quoi un flux gzip pourrait
# épuiser la mémoire de la fonction.
MAX_BODY_GZIP = 64 * 1024 * 1024

# ── Chargement des artefacts (une fois, au démarrage à froid) ──────────
# Un plantage pendant l'évaluation du module produit sur Vercel un
# 500 FUNCTION_INVOCATION_FAILED sans aucune log : le wrapper runtime n'a
# pas encore démarré. On écrit donc la cause sur stderr AVANT de remonter —
# les logs runtime captent stderr, même dans ce cas.
import sys as _sys
import traceback as _tb


def _diagnostic(where: str) -> None:
    print(f"\n[MS-Transformer] ÉCHEC au chargement : {where}", file=_sys.stderr)
    print(f"[MS-Transformer] BASE={BASE} exists={BASE.exists()}", file=_sys.stderr)
    for p in (MODELS / "scaler.pkl", MODELS / "supervised_hgb.pkl",
              MODELS / "supervised_hgb.npz", RESULTS / "metrics.json",
              BASE / "public" / "index.html"):
        print(f"[MS-Transformer]   {p} exists={p.exists()}", file=_sys.stderr)
    try:
        print(f"[MS-Transformer] contenu de BASE : "
              f"{sorted(x.name for x in BASE.iterdir())}", file=_sys.stderr)
    except Exception:
        pass
    _tb.print_exc()


try:
    scaler = joblib.load(MODELS / "scaler.pkl")
    _hgb = np.load(MODELS / "supervised_hgb.npz", allow_pickle=False)
    HGB = {
        "model": joblib.load(MODELS / "supervised_hgb.pkl"),
        "mu": _hgb["mu"],
        "sd": _hgb["sd"],
        "n_net": int(_hgb["n_net"]),
    }
except BaseException:
    _diagnostic("artefacts de modèle")
    raise

N_NET = HGB["n_net"]                    # 77 colonnes réseau
N_FEATURES = int(scaler.n_features_in_)  # 102 = 77 réseau + 25 système
N_SYS = N_FEATURES - N_NET              # 25

# Seuil publié : point de fonctionnement du mémoire — EVT (GPD) ajustée sur
# le trafic bénin de test, 9 % de fausses alertes ciblées. Il est GELÉ : un
# seuil doit venir du trafic de référence, jamais du lot téléversé. L'interface
# Streamlit, elle, le recalcule sur le lot bénin de test (curseur réglable).
try:
    _m = json.load(open(RESULTS / "metrics.json", encoding="utf-8"))["global"]
    THRESHOLD = float(_m["threshold"])
    THRESHOLD_SOURCE = (f"results/metrics.json · {_m['threshold_method']} · "
                        f"FPR cible {_m['target_fpr'] * 100:g} %")
except Exception:
    THRESHOLD = float(_hgb["threshold"])
    THRESHOLD_SOURCE = ("models/supervised_hgb.npz · quantile 0,91 du trafic "
                        "bénin d'entraînement")

# ── Prétraitement : copies conformes des fonctions de app.py ───────────
# Reprises à l'identique de l'interface Streamlit (app.py) : la démo en ligne
# doit produire les MÊMES scores que l'interface locale sur le même fichier.
# Toute modification de ces fonctions dans app.py doit être répercutée ici.

SYSCALL_VOCAB = ["open", "read", "close", "socket", "connect", "send", "recv",
                 "mmap", "write", "fsync", "flood", "hulk", "scan", "auth",
                 "fail", "bruteforce", "execve", "chmod", "http",
                 "injection", "irc", "beacon", "ptrace", "exfiltration",
                 "unknown"]


def proxy_edr_like(X_net, seed: int = 42):
    """Reconstruit la branche système exactement comme 01_data_preparation.py.

    Un fichier CICIDS brut ne contient pas ces 25 colonnes : le pipeline les
    DÉRIVE du trafic (durée, volumes, tailles, port). On rejoue donc le même
    calcul plutôt que de compléter par des zéros.

    Limite : les percentiles sont calculés sur le lot fourni, et un bruit de
    graine fixe est ajouté. Le résultat est très proche de celui de
    l'entraînement, mais pas identique au bit près — les scores sont valides
    en ordre de grandeur, non superposables au chiffre du mémoire.
    """
    rng = np.random.default_rng(seed)
    n, d = X_net.shape
    X = np.nan_to_num(X_net.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    idx = [0, 1, 2, 3, 4, 5] if d >= 6 else list(range(d))
    cols = []
    for j in idx:
        c = X[:, j]
        lo, hi = np.percentile(c, 1), np.percentile(c, 99)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            cols.append(np.zeros(n))
        else:
            cols.append(np.clip((c - lo) / (hi - lo), 0, 1))
    out = np.zeros((n, len(SYSCALL_VOCAB)), dtype=np.float32)
    for j, c in enumerate(cols):
        bins = np.minimum((c * 5).astype(int), 4)
        for b in range(5):
            mask = bins == b
            if not mask.any():
                continue
            out[mask, (j * 3 + b * 2) % len(SYSCALL_VOCAB)] += 1.0
            out[mask, (j * 5 + b) % len(SYSCALL_VOCAB)] += 0.5
    out += rng.normal(0, 0.08, out.shape).astype(np.float32)
    return np.clip(out, 0, None)


LABEL_NAMES = ("label", "labels", "class", "classe", "attack", "attack_type",
               "attack type", "category", "categorie", "catégorie", "target",
               "type", "classe reelle", "class_label")


def extraire_etiquettes(df):
    """Sépare la colonne de classe du reste du fichier (identique à app.py).

    Un parquet CICIDS brut porte une colonne « Label » en texte. Elle n'est
    pas une feature : il faut la RETIRER du tableau numérique — sinon un
    label codé 0/1 serait compté comme une colonne de plus et décalerait
    tout — et la conserver à part pour mesurer le rappel du lot.
    """
    for c in df.columns:
        if str(c).strip().lower() in LABEL_NAMES:
            lab = df[c].astype(str).values
            return df.drop(columns=[c]), lab, str(c)
    return df, None, None


def ordre_colonnes_suspect(X_net, mu, sd) -> float:
    """Part des colonnes dont la moyenne s'écarte de plus de 4 écarts-types.

    Détecte un fichier dont les 77 colonnes ne sont pas dans le même ordre
    que X_train.npy : les valeurs seraient alors associées aux mauvaises
    features, et les scores n'auraient aucun sens en paraissant normaux.
    """
    try:
        m = X_net.mean(axis=0)
        ref_mu, ref_sd = mu[:len(m)], sd[:len(m)]
        ok = np.isfinite(ref_sd) & (ref_sd > 1e-9)
        if ok.sum() < 10:
            return 0.0
        ecart = np.abs(m[ok] - ref_mu[ok]) / ref_sd[ok]
        return float((ecart > 4.0).mean())
    except Exception:
        return 0.0


def hgb_score(X_scaled: np.ndarray) -> np.ndarray:
    """Probabilité d'attaque du gradient boosting (identique à app.py).

    Le détecteur a été entraîné sur les features brutes standardisées avec
    les statistiques du train : on déstandardise la partie réseau, puis on
    réajuste avec mu/sd lus dans le .npz écrit à l'entraînement.
    """
    n = HGB["n_net"]
    A = X_scaled[:, :n] * scaler.scale_[:n] + scaler.mean_[:n]
    Z = (A - HGB["mu"]) / HGB["sd"]
    return HGB["model"].predict_proba(Z)[:, 1]


# ── Pipeline de scoring ────────────────────────────────────────────────
def _score_csv(raw: bytes) -> dict:
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"CSV illisible : {e}")
    if df.empty:
        raise HTTPException(status_code=400, detail="Le fichier ne contient aucun flux.")

    sampled = False
    if len(df) > MAX_ROWS:
        # Tirage aléatoire et non tête de fichier : sur un fichier trié
        # (« BENIGN d'abord »), les premières lignes ne contiendraient qu'une
        # seule classe et le taux d'alertes serait faux.
        df = df.sample(n=MAX_ROWS, random_state=0).reset_index(drop=True)
        sampled = True

    df, labels, label_col = extraire_etiquettes(df)
    X = df.select_dtypes(include=[np.number]).values

    reconstructed = False
    if X.shape[1] == N_NET:
        part = ordre_colonnes_suspect(X, HGB["mu"], HGB["sd"])
        if part > 0.25:
            raise HTTPException(
                status_code=400,
                detail=(f"Ordre des colonnes incohérent — {part * 100:.0f} % des colonnes "
                        f"ont une moyenne très éloignée de celle vue à l'entraînement. "
                        f"Le fichier contient bien {N_NET} colonnes, mais probablement pas "
                        f"les mêmes, ou pas dans le même ordre. Les scores n'auraient aucun "
                        f"sens. Téléverse data/sample_demo.csv, dont l'ordre est garanti."))
        X = np.hstack([X, proxy_edr_like(X)])
        reconstructed = True

    if X.shape[1] != N_FEATURES:
        raise HTTPException(
            status_code=400,
            detail=(f"Format incompatible — le fichier fournit {X.shape[1]} colonnes "
                    f"numériques, le modèle en attend {N_FEATURES} ({N_NET} réseau + "
                    f"{N_SYS} système). Un fichier de {N_NET} colonnes réseau seules est "
                    f"accepté : la branche système est alors reconstruite."))

    Xs = scaler.transform(X[:, :N_FEATURES])
    scores = np.asarray(hgb_score(Xs), dtype=np.float64)
    finite = np.isfinite(scores)
    alert = np.zeros(len(scores), dtype=bool)
    alert[finite] = scores[finite] > THRESHOLD

    out = {
        "detector": "supervisé(HGB) · gradient boosting sur les 77 colonnes réseau",
        "n": int(len(scores)),
        "alerts": int(alert.sum()),
        "rate": round(float(alert.mean()), 4),
        "threshold": THRESHOLD,
        "threshold_source": THRESHOLD_SOURCE,
        "reconstructed": reconstructed,
        "label_column": label_col,
        "sampled": sampled,
        "max_rows": MAX_ROWS,
        "non_finite": int((~finite).sum()),
    }

    if labels is not None:
        lab = np.array([str(v) for v in labels])
        is_ben = np.array(["BENIGN" in v.upper() for v in lab])
        atk = ~is_ben
        if atk.any():
            out["measured_recall"] = float(alert[atk].mean())
        if is_ben.any():
            out["measured_fpr"] = float(alert[is_ben].mean())
        fams = {}
        for f in sorted(set(lab[atk])):
            m = lab == f
            fams[f] = {"n": int(m.sum()), "recall": float(alert[m].mean())}
        out["families"] = fams

    # 50 flux les plus suspects — rang calculé sur les scores finis seulement :
    # un NaN trié en tête ressemblerait à la menace la plus forte.
    rank = np.where(finite, scores, -np.inf)
    idx = np.argsort(rank)[::-1][:50]
    out["top"] = [{"i": int(i), "score": float(scores[i]), "alert": bool(alert[i]),
                   "label": (str(labels[i]) if labels is not None else None)}
                  for i in idx]
    return out


# ── API ────────────────────────────────────────────────────────────────
app = FastAPI(title="MS-Transformer · scoring du détecteur retenu",
              description="Prétraitement identique à l'interface Streamlit (app.py).")

# Chaque route est déclarée DEUX fois : selon sa configuration de routage,
# Vercel transmet le chemin avec ou sans le préfixe /api (api/index.py est
# monté à /api). Les deux formes sont donc servies — /score et /api/score.


@app.post("/score")
@app.post("/api/score")
async def score(request: Request):
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_BODY:
        raise HTTPException(
            status_code=413,
            detail=(f"Requête trop volumineuse ({int(declared) // 1024} Ko) : la limite "
                    f"des fonctions Vercel est ~4,5 Mo (≈ {MAX_ROWS} flux selon la "
                    f"largeur des nombres). Compresse le fichier, ou utilise le script "
                    f"verifier_lot.py (aucun plafond) pour noter un fichier entier."))
    body = await request.body()
    if len(body) > MAX_BODY:
        raise HTTPException(status_code=413, detail="Requête trop volumineuse.")

    # `Content-Encoding: gzip` — la page compresse le fichier avant l'envoi
    # (un CSV de flux se compresse ~7 fois). C'est ce qui permet de noter un
    # fichier de 26 Mo alors que les fonctions Vercel plafonnent à 4,5 Mo.
    enc = (request.headers.get("content-encoding") or "").lower()
    if enc == "gzip":
        try:
            import gzip
            raw = gzip.decompress(body)
        except (OSError, EOFError, ValueError, zlib.error) as e:
            # gzip.decompress lève EOFError sur un flux tronqué et zlib.error
            # sur des données corrompues : les deux sont des erreurs de
            # l'utilisateur (400), pas un plantage du serveur (500).
            raise HTTPException(status_code=400,
                                detail=f"Corps gzip illisible : {e}")
        if len(raw) > MAX_BODY_GZIP:
            raise HTTPException(
                status_code=413,
                detail=(f"Fichier trop volumineux une fois décompressé "
                        f"({len(raw) // (1024 * 1024)} Mo, plafond {MAX_BODY_GZIP // (1024 * 1024)} Mo)."))
        body = raw
    elif enc and enc not in ("identity", ""):
        raise HTTPException(status_code=415,
                            detail=f"Encodage non supporté : {enc} (gzip attendu).")
    return _score_csv(body)


@app.get("/health")
@app.get("/api/health")
def health():
    return {"status": "ok", "threshold": THRESHOLD,
            "n_features": N_FEATURES, "n_net": N_NET, "n_sys": N_SYS}


@app.get("/api/debug")
def debug():
    """Inventaire du bundle — diagnostic de démarrage (aucune donnée sensible)."""
    def tree(p: Path, prefix: str = ""):
        out = []
        try:
            for x in sorted(p.iterdir()):
                rel = prefix + x.name
                if x.is_file():
                    out.append(f"{rel} ({x.stat().st_size} o)")
                elif x.is_dir() and not x.name.startswith("__"):
                    out.extend(tree(x, rel + "/"))
        except Exception as e:                      # noqa: BLE001
            out.append(f"{prefix}<erreur: {e}>")
        return out
    return {
        "status": "ok",
        "python": _sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "base": str(BASE),
        "threshold": THRESHOLD,
        "bundle": tree(BASE),
    }


# ── Fichiers de résultats servis par l'API ──────────────────────────────
# Le montage StaticFiles ci-dessous suffit en local ; derrière le routeur
# Vercel, il a fait défaut une fois (la page chargeait mais results/*.json
# tombaient en 404). Ces routes lisent les fichiers avec Python — comme le
# chargement des modèles, qui fonctionne — et passent avant le montage.
import re as _re

_SAFE_NAME = _re.compile(r"^[A-Za-z0-9_.-]+$")


def _serve_public(sub: str, name: str):
    if not _SAFE_NAME.match(name):
        raise HTTPException(status_code=400, detail="Nom de fichier invalide.")
    p = BASE / "public" / sub / name
    if p.suffix not in {".json", ".csv", ".png"} or not p.is_file():
        raise HTTPException(status_code=404, detail=f"{sub}/{name} introuvable.")
    from fastapi.responses import FileResponse
    return FileResponse(p)


@app.get("/results/{name}")
@app.get("/api/results/{name}")
def results_file(name: str):
    return _serve_public("results", name)


@app.get("/data/{name}")
@app.get("/api/data/{name}")
def data_file(name: str):
    return _serve_public("data", name)


# Fichiers statiques (public/) : servis en local par ce même processus.
# Sur Vercel, le CDN les sert avant la fonction. Monté APRÈS les routes API :
# l'ordre de déclaration détermine qui gère un chemin partagé.
try:
    app.mount("/", StaticFiles(directory=BASE / "public", html=True), name="public")
except BaseException:
    _diagnostic("montage des fichiers statiques")
    raise
