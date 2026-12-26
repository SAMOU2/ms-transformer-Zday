# Adaptateur Vercel — MS-Transformer

Ce dossier rend le projet déployable sur **Vercel**, qui n'accepte pas
l'interface Streamlit de la racine (`app.py`) : son constructeur Python
attend une fonction serverless exportant `app`/`application`/`handler`
(`PYTHON_ENTRYPOINT_NOT_FOUND`), alors que Streamlit est un serveur persistant
avec WebSocket.

Ce n'est **pas** une réécriture de l'interface : c'est un adaptateur qui
expose le **détecteur retenu** (gradient boosting, AUROC 0,9668) derrière une
API FastAPI, avec le même prétraitement que `app.py`, et une page statique
qui présente les résultats publiés.

## Déploiement

**Aucun réglage dans le dashboard n'est nécessaire.** Le `pyproject.toml` à
la racine du dépôt pointe explicitement l'adaptateur :

```toml
[tool.vercel]
entrypoint = "vercel.api.index:app"
```

C'est exactement la correction suggérée par le message d'erreur de Vercel
(`PYTHON_ENTRYPOINT_NOT_FOUND` : il trouve `app.py` à la racine, qui n'exporte
pas `app`, et signale `vercel/api/index.py` comme point d'entrée potentiel).
Les dépendances de l'API sont listées dans le même `pyproject.toml` (pas
celles de `app.py` : torch dépasserait la limite des fonctions), et
`.vercelignore` exclut du bundle l'interface Streamlit, le pipeline et les
données volumineuses.

1. Vercel → *Add New* → *Project* → importer `SAMOU2/ms-transformer-Zday`.
2. *Deploy*. Vercel lit `pyproject.toml`, installe les dépendances de
   l'API et sert la page via la fonction (le montage `StaticFiles` de
   `api/index.py`).

**Alternative** : *Settings → General → Root Directory → `vercel`* isole le
projet sur ce dossier — Vercel détecte alors `api/index.py` tout seul, lit
`requirements.txt` et `.python-version` ici, et sert `public/` depuis le CDN
au lieu de la fonction. Les deux modes fonctionnent ; le premier ne demande
aucune action manuelle.

### Robustesse du démarrage à froid

Trois fichiers à la racine sécurisent le démarrage de la fonction (un
plantage pendant l'évaluation du module produit un `500
FUNCTION_INVOCATION_FAILED` **sans aucune log** — symptôme observé) :

- **`.python-version`** (`3.12`) : épingle la version de Python. Sans elle,
  Vercel choisit sa version par défaut, qui peut dériver ; les déploiements
  sur 3.13 ont connu des échecs de démarrage à froid signalés par la
  communauté. Le `vercel/.python-version` ne s'applique qu'en mode
  *Root Directory*.
- **`vercel.json`** : `functions.includeFiles` garantit que `vercel/models/`
  (`.pkl`, `.npz`) et `vercel/public/` (résultats, figures, échantillon)
  sont embarqués dans le bundle — les fichiers non-Python ne sont pas
  détectés comme des imports et peuvent manquer à l'exécution.
- **`api/index.py`** : si le chargement des artefacts ou le montage des
  fichiers statiques échoue, la cause complète (chemins attendus, existence
  de chaque fichier, contenu du répertoire, traceback) est écrite sur
  **stderr** avant de remonter — les logs runtime de Vercel captent stderr,
  même pour un plantage au démarrage.

## Ce qui fonctionne en ligne

- **Démonstration live** : téléverser un CSV (~2 000 flux max — taille des
  requêtes Vercel) ou charger l'échantillon de 200 flux réels → scores et
  alertes du détecteur retenu, au seuil publié (EVT, 9 % de fausses alertes
  ciblées).
- **Résultats publiés** : lus dans `public/results/` au chargement de la
  page — aucun chiffre n'est écrit en dur dans le HTML.
- Fichiers acceptés : 102 colonnes brutes + `label` (analyse directe), ou
  77 colonnes réseau seules (branche système reconstruite par `proxy_edr`,
  avec contrôle d'ordre des colonnes comme dans `app.py`).

## Ce qui ne fonctionne pas ici

- L'interface Streamlit complète (parcours en étapes, rejeu, mode direct,
  comparaison live des trois détecteurs) : elle reste sur
  [Streamlit Community Cloud](https://share.streamlit.io) ou Render —
  voir le README de la racine, §7.
- Les modes **MS-Transformer** et **one-class** en live : ils exigent torch
  (hors limite de taille des fonctions Vercel) et `models/features_maha.npz`
  (absent du dépôt). Leurs chiffres publiés sont affichés, pas recalculés.
- Le collecteur CICFlowMeter et les écritures de session : pas de disque
  persistant, pas de capture réseau sur une fonction serverless.

## Rafraîchir les copies

`models/` et `public/results/` sont des **copies** des artefacts de la
racine (le dossier racine Vercel est isolé). Après une réévaluation :

```bash
cp models/scaler.pkl models/supervised_hgb.pkl models/supervised_hgb.npz vercel/models/
cp results/metrics.json results/metrics_per_class.csv results/contraste.json vercel/public/results/
cp results/fig_roc.png results/fig_recall_class.png results/fig_confusion.png results/fig_pr.png vercel/public/results/
```

### L'échantillon de démo

`public/data/sample_demo.csv` contient **200 flux réels** (170 BENIGN + 30
attaques, 5 familles, graine 0) extraits de `data/processed_600k_copy/`.
Attention : cette extraction (600 000 flux) n'est **pas** celle de l'évaluation
du mémoire (30 496 flux) — le point de fonctionnement ne s'y transfère pas
exactement (mesuré : rappel 70 %, fausses alertes 20,6 %, contre 93,12 % et
9,03 % publiés). La page l'annonce explicitement.

Pour rejouer le point de fonctionnement publié, remplacez l'échantillon par
200 lignes de **votre** `data/processed/demo_sample.csv` (jeu de 30k, produit
par `01_data_preparation.py`) :

```bash
python - <<'EOF'
import pandas as pd
df = pd.read_csv("data/processed/demo_sample.csv")
quota = [("BENIGN",170),("PortScan",8),("Web Attack - Brute Force",8),
         ("Bot",8),("Web Attack - XSS",4),("Web Attack - Sql Injection",2)]
parts = [df[df["label"]==lab].sample(n=k, random_state=0) for lab,k in quota]
pd.concat(parts).sample(frac=1, random_state=0).to_csv(
    "vercel/public/data/sample_demo.csv", index=False)
EOF
```

## Test local

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r vercel/requirements.txt uvicorn   # uvicorn : local seulement
cd vercel && uvicorn api.index:app --port 8799
# → http://localhost:8799/            (page)
# → http://localhost:8799/api/health  (sonde)
```

Les routes `/score` et `/api/score` (ainsi que `/health` et `/api/health`)
sont toutes deux déclarées : selon sa configuration de routage, Vercel
transmet le chemin avec ou sans le préfixe `/api`.
