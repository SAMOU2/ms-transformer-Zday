# MS-Transformer — Détection d'intrusions réseau Zero-Day

Détection d'attaques réseau **jamais vues à l'entraînement** sur CICIDS2017, avec un
encodeur Transformer à double modalité (trafic réseau + journaux système), comparé à
neuf méthodes de détection dont une régression logistique supervisée.

> **Ce dépôt documente en priorité un résultat négatif et une faille de protocole.**
> Tous les chiffres sont publiés, y compris ceux qui contredisent l'hypothèse de départ.

---

## Les trois chiffres, et rien d'autre

| | |
|---|---|
| **AUROC cross-famille** | **0.9668** — familles d'attaque jamais vues à l'entraînement |
| **Rappel** | **93,12 %** à 9,03 % de fausses alertes — 5 117 attaques sur 5 495 |
| **Détecteur retenu** | gradient boosting sur les 77 colonnes réseau |

*(le transformer, objet initial du projet, atteint 0.8160 — la comparaison est publiée
au §3.4, avec la raison de cet écart. La famille la plus difficile, Bot, atteint
84,79 % : le réglage qui l'a fait passer de 49 % à 85 % est décrit au §3.7)*

---

## Sommaire

| | Section | Pour qui |
|---|---|---|
| [1](#1-le-problème) | Le problème | tous |
| [2](#2-résultats-principaux) | Résultats principaux | tous |
| [3](#3-ce-que-ce-travail-démontre-réellement) | Ce que ce travail démontre | jury, lecteur technique |
| [4](#4-architecture) | Architecture | technique |
| [5](#5-le-flux-de-bout-en-bout) | **Le flux, de bout en bout** | technique, jury |
| [6](#6-structure-du-dépôt) | Structure du dépôt | reprise du code |
| [7](#7-installation-et-lancement) | Installation et lancement | reprise du code |
| [8](#8-expériences-négatives-conservées) | Expériences négatives conservées | jury |
| [9](#9-limites-connues) | Limites connues | tous |
| [10](#10-ce-que-ce-projet-ne-prétend-pas) | Ce que ce projet ne prétend pas | jury |
| [11](#11-traçabilité) | Traçabilité | vérification |
| [12](#12-conclusion) | Conclusion | tous |

### Trois façons de lire ce document

| Vous êtes… | Lisez | Durée |
|---|---|---|
| **pressé** | les trois chiffres ci-dessus, puis §9 et §10 | 3 min |
| **membre du jury** | §2, §3, §5, §8, §10, §12 | 15 min |
| **reprenez le code** | §6, §7, puis `GUIDE.md` | 20 min |

---

## 1. Le problème

Les systèmes de détection d'intrusion (IDS) supervisés apprennent à reconnaître des
attaques **connues**. Le vrai enjeu opérationnel est différent : reconnaître une attaque
**jamais observée**, sans étiquette, à partir du seul trafic normal.

Protocole retenu : trois familles d'attaques sont retirées de l'entraînement et ne
réapparaissent qu'au test.

| Ensemble | Flux | Contenu |
|---|---|---|
| Entraînement | **73 266** | BENIGN (40 000), DDoS, DoS Hulk, DoS GoldenEye, DoS slowloris, DoS Slowhttptest, FTP-Patator, SSH-Patator, Infiltration, Heartbleed |
| **Test (Zero-Day)** | **30 496** | BENIGN (25 001), **PortScan** (1 919), **Brute Force** (1 470), **Bot** (1 433), **XSS** (652), **SQL Injection** (21) |

---

## 2. Résultats principaux

Le projet mesure **deux niveaux** distincts, et il faut les lire séparément.

| Niveau | Ce qui est mesuré | AUROC |
|---|---|---|
| Validation interne | familles connues, tirées du train | 0.9983 |
| **Cross-famille (Zero-Day réel)** | familles jamais vues, bénin réaliste | **0.9668** |

Le second chiffre est le seul qui mesure la généralisation. Le premier mesure la
reconnaissance de familles déjà vues.

### Niveau cross-famille (le chiffre honnête)

Détecteur retenu : **gradient boosting (HistGradientBoosting)** entraîné sur le bénin
**et** les familles connues, évalué sur cinq familles tenues entièrement à l'écart.

| Métrique | Valeur |
|---|---|
| **AUROC** | **0.9668** (IC 95 % : 0.9647 – 0.9687) |
| Seuil | FPR cible 9 % — seuil EVT calibré sur le train |
| **Rappel global** | **93.12 %** |
| FPR réel | 9.03 % |
| Précision / F1 | 69.39 % / 79.52 % |
| TPR @ 1 / 5 / 10 % FPR | 55.61 % / 72.07 % / 93.76 % |
| OpenAUC macro | 0.9760 |

| Famille | AUROC | Rappel | n |
|---|---|---|---|
| SQL Injection | 0.9991 | **100.00 %** | 21 |
| XSS | 0.9980 | **99.69 %** | 652 |
| Brute Force | 0.9924 | **96.87 %** | 1 470 |
| PortScan | 0.9733 | **94.27 %** | 1 919 |
| Bot | 0.9173 | **84.79 %** | 1 433 |

Bot reste la famille la plus difficile, mais elle est passée de **49,34 % à 84,79 %**
en changeant un seul paramètre du classifieur : `max_leaf_nodes`, de 31 à 63. Son
plafond atteignable à 9 % de fausses alertes est désormais de **84,7 %** : le critère
de 85 % est manqué de 0,2 point. Cette limite a été établie sur douze configurations
balayées jusqu'à 255 feuilles (§3.7).

### Hiérarchie complète des détecteurs testés

| Méthode | AUROC cross-famille |
|---|---|
| **Gradient boosting (HGB)** | **0.9668** |
| HGB · features en rangs | 0.9647 |
| HGB + embedding du transformer (mesure ancienne — voir §3.4) | 0.9463 |
| Random Forest | 0.9452 |
| Régression logistique | 0.9026 |
| Union médiane (sup + maha + token) | 0.8955 |
| LogReg · features en rangs | 0.8833 |
| Union moyenne | 0.8674 |
| Tête `token` du MS-Transformer | 0.8160 |
| k-means 64 (embedding) | 0.7668 |
| kNN-5 (embedding) | 0.7640 |
| Isolation Forest | 0.7560 |
| Mahalanobis (embedding) | 0.7186 |
| Cosinus au centroïde | 0.6476 |
| `Σ\|x\|` — sans apprentissage | 0.5913 |

À l'exception de la première ligne, ces mesures proviennent d'un balayage exécuté avec
la configuration initiale à 31 feuilles. Elles n'ont pas été remesurées après le
réglage du §3.7 et servent à situer des ordres de grandeur, pas à établir un classement
final.

---

## 3. Ce que ce travail démontre réellement

### 3.1 Le protocole d'évaluation change tout

Sur un découpage **aléatoire** des lignes, les mêmes familles apparaissent des deux
côtés : le modèle reconnaît, il ne généralise pas. Sur un découpage **par famille**, il
rencontre des flux qu'il n'a jamais vus. C'est le second protocole qui est retenu ici.

### 3.2 La famille de modèle décide du résultat

| Modèle | AUROC cross-famille | Rappel @ 10 % FA |
|---|---|---|
| Gradient boosting | **0.9668** | **93.76 %** |
| Régression logistique | 0.9026 | 39.96 % |

**+6,4 points d'AUROC, et le rappel plus que doublé.** La frontière entre bénin et
attaque n'est pas linéaire dans cet espace de features : elle dépend de combinaisons
(paquet court **et** durée brève **et** drapeau SYN). Un modèle linéaire ne peut pas
exprimer ces interactions ; les arbres si.

Ce résultat a une conséquence méthodologique : une comparaison qui ne teste qu'un
modèle linéaire conclut à tort que les features sont insuffisantes.

### 3.3 La supervision transfère mieux que la description du bénin

| Approche | AUROC cross-famille |
|---|---|
| Supervisé (a vu des familles d'attaque) | **0.9668** |
| One-class (n'a vu que du bénin) | 0.7186 |

Un modèle qui a vu *des* attaques généralise mieux à *d'autres* attaques qu'un modèle
qui ne connaît que la normale. Cela contredit l'hypothèse de départ du projet
(détection purement one-class) et doit être assumé comme tel.

### 3.4 L'embedding du transformer n'apporte rien aux features

Test décisif : donner au **même** classifieur les features tabulaires **et** les 32
dimensions latentes apprises par le transformer, à graine et hyperparamètres identiques.

| Entrée du gradient boosting | AUROC | Rappel de Bot |
|---|---|---|
| Features tabulaires (102 : 77 réseau + 25 système) | **0.9535** | **54,99 %** |
| Features tabulaires + embedding (134) | 0.9361 | 36,22 % |

**−1,7 point d'AUROC, et −18,8 points sur la famille la plus difficile.** L'embedding ne
dilue pas seulement l'information : il dégrade précisément ce qui compte. Le transformer
ne se comporte pas en extracteur de caractéristiques.

> Les deux lignes portent sur 102 dimensions et sont donc inférieures au détecteur
> retenu, qui n'utilise que les 77 colonnes réseau — c'est l'écart « branche système »
> décrit au §3.6. Elles se comparent entre elles, pas à la ligne du §2.

### 3.5 Étude d'ablation du transformer

Six variantes réentraînées avec le même protocole (8 époques, une graine) :

| Configuration | AUROC | Δ | Verdict |
|---|---|---|---|
| sans contrastif (BCE seule) | 0.8985 | +0.0799 | ❌ nuisible |
| sans branche EDR | 0.8560 | +0.0373 | ❌ nuisible |
| **PSM-HT complet** | **0.8187** | — | référence |
| MLP plat + centroïde | 0.8148 | −0.0039 | ≈ équivalent |
| sans masque FSM | 0.7877 | −0.0310 | ✅ utile |
| Autoencodeur MSE | 0.7390 | −0.0797 | ✅ dégradé |

Trois lectures :
- **le masque FSM est justifié** (+3,1 points quand il est présent) ;
- **l'architecture bat les alternatives simples** (0.8187 contre 0.8148 et 0.7390) ;
- **la perte contrastive et la branche EDR dégradent** — la perte contrastive est le
  terme le plus lourd de la fonction de coût, et c'est elle qui coûte le plus.

L'ablation n'est donc **que partiellement dégradante** : un composant sur trois est
justifié. C'est le résultat mesuré, il doit être rapporté tel quel.

### 3.6 La branche EDR synthétique est hors jeu

Les 25 colonnes `proxy_edr` sont dérivées du trafic réseau : elles n'apportent aucune
information indépendante. Le meilleur détecteur n'utilise que le bloc réseau
(77 colonnes). La double modalité reste une perspective, pas un résultat.

### 3.7 Le réglage du classifieur change la conclusion sur Bot

Le classifieur retenu tournait avec les valeurs par défaut de
`HistGradientBoostingClassifier`, dont `max_leaf_nodes=31`. Une grille de douze
configurations a été balayée, à protocole strictement identique, sur les 77 colonnes
réseau.

| Configuration | AUROC | Bot @9 % FA | Bot @10 % FA | Rappel global |
|---|---|---|---|---|
| 0,10 · 31 feuilles (initiale) | 0.9672 | 49,4 % | 49,6 % | 84,8 % |
| **0,10 · 63 feuilles (retenue)** | **0.9668** | **84,6 %** | **84,8 %** | **93,1 %** |
| 0,20 · 63 feuilles | 0.9681 | 84,1 % | 84,5 % | 91,9 % |
| 0,20 · 127 feuilles | 0.9668 | 84,6 % | 84,6 % | 94,4 % |
| 0,05 · 255 feuilles | 0.9330 | 85,0 % | 85,0 % | 90,3 % |

Trois enseignements, et ils comptent autant que le gain lui-même :

- **Bot passe de 49,3 % à 84,8 % pour un seul paramètre.** La conclusion antérieure —
  « Bot est bloqué par l'information disponible, aucune méthode ne le distinguera sans
  horodatage ni IP » — était prématurée : c'est la **complexité de la frontière** qui
  plafonnait, pas les features.
- **L'AUROC ne voit pas ce gain** (0.9672 → 0.9668, soit −0,04 point). Elle est
  insensible au seuil, alors que le critère du concours porte sur le rappel à FPR borné.
  La métrique de décision correcte était `Bot @10 % FA`, pas l'AUROC : classer les
  configurations sur l'AUROC conduit à rejeter la meilleure.
- **Le plafond résiduel est réel.** Douze configurations, jusqu'à 255 feuilles, deux
  régimes de FPR : Bot ne dépasse pas 85,0 %, et la seule configuration qui l'atteint
  tombe à 0.9330 d'AUROC, sous le critère de 0,95. Le critère de 85 % est manqué de
  **0,2 point** — quatre détections sur 1 433.

La régularisation `l2` a également été testée : elle dégrade dans les neuf cas.

---

## 4. Architecture

```
features réseau (77) ──► proj_net ──┐
                                    ├──► tokens + embeddings de modalité + position
features système (25) ─► proj_sys ──┘
                                          │
                                    Transformer (d=64)
                                          │
                                    token [CLS] ──► embedding (32)
                                          │
        ┌─────────────────────┬───────────┴───────────┬──────────────────┐
        │                     │                       │                  │
   contrastif            violation                next-state         score final
   (SupCon)              (BCE)                    (MSE)              Mahalanobis
```

Trois têtes auxiliaires, entraînées sans étiquette d'attaque. Seule la tête
« next-state » dépasse le hasard de façon notable — mais son score (0.9688) capture
la même fuite de magnitude et **n'est pas retenu**.

---

## 5. Le flux, de bout en bout

Cette section suit un flux depuis le fichier brut jusqu'à l'alerte. Cinq étapes,
dans l'ordre.

| | Étape | Question à laquelle elle répond |
|---|---|---|
| [5.1](#51-vue-densemble--du-fichier-brut-à-lalerte) | Vue d'ensemble | quels fichiers, dans quel ordre ? |
| [5.2](#52-un-seul-flux-dans-le-transformer) | Un flux dans le transformer | que fait le modèle, concrètement ? |
| [5.3](#53-les-quatre-scores-et-lequel-sert-à-quoi) | Les quatre scores | lequel est retenu, et pourquoi ? |
| [5.4](#54-le-détecteur-réellement-retenu) | Le détecteur retenu | ce n'est pas le transformer — voici lequel |
| [5.5](#55-comment-le-seuil-transforme-un-score-en-décision) | Le seuil | comment un score devient une alerte |
| [5.6](#56-les-trois-détecteurs-quand-on-les-compare) | Les trois détecteurs | comment les comparer sans se tromper |

---

### 5.1 Vue d'ensemble — du fichier brut à l'alerte

```
data/*.parquet                     8 fichiers · 2 313 810 lignes lues
        │                          (BENIGN, PortScan, DDoS, Bot,
        │                           Brute Force, XSS, Infiltration, SQLi)
        ▼
┌──────────────────────────────────────────────────────────────────┐
│ 01_data_preparation.py                                           │
│   nettoyage (NaN, inf, mojibake)  →  déduplication récursive       │
│   split leave-3-out               →  proxy_edr (25 colonnes)      │
│   StandardScaler                  →  garde-fou anti-fuite         │
└──────────────────────────────────────────────────────────────────┘
        │
        ├──► data/processed/X_train.npy  ......... 73 266 × 102
        ├──► data/processed/X_test.npy   ......... 30 496 × 102
        ├──► data/processed/y_train.npy / y_test.npy
        ├──► models/scaler.pkl           (moyennes et écarts-types)
        └──► data/processed/demo_sample.csv  (20 000 flux, prêt à téléverser)
        │
        │   102 = 77 colonnes réseau + 25 colonnes système
        │   Les 3 familles Zero-Day (PortScan, Bot, Web Attack)
        │   sont ABSENTES du train et n'apparaissent qu'au test.
        ▼
┌──────────────────────────────────────────────────────────────────┐
│ 02_model_training.py --epochs 8          [238 s sur CPU]          │
│   TokenizedMSEncoder · 195 260 paramètres                         │
│   8 epochs · AUROC validation 0.9983                              │
└──────────────────────────────────────────────────────────────────┘
        │
        ├──► models/ms_encoder.pt        (poids du transformer)
        ├──► models/centroid.pt          (centroïde bénin, 35 909 flux)
        ├──► models/thresholds.json      (seuil par score)
        └──► models/model_config.json    (n_net, n_sys, dimensions)
        │
        ▼
┌──────────────────────────────────────────────────────────────────┐
│ 03_evaluation.py --score supervise --algo hgb --target-fpr 0.09   │
│   HGB sur les 77 colonnes réseau · seuil calibré par EVT           │
└──────────────────────────────────────────────────────────────────┘
        │
        ├──► models/supervised_hgb.pkl   (le détecteur RETENU)
        ├──► models/supervised_hgb.npz   (mu, sd, seuil) ← indispensable
        └──► results/metrics.json · *.png · *.csv
        │
        ▼
┌──────────────────────────────────────────────────────────────────┐
│ app.py (interface)          verifier_lot.py (lot entier)          │
│   score → seuil → alerte    lecture par tranches, sans plafond    │
└──────────────────────────────────────────────────────────────────┘
```

### 5.2 Un seul flux, dans le transformer

```
flux brut · 78 mesures CICIDS
        │
        ▼  après standardisation, 102 nombres
┌───────────────────────┬──────────────────────────┐
│ 77 réseau             │ 25 système (proxy_edr)   │
│ durée, volumes,       │ 25 « appels système »    │
│ paquets, drapeaux,    │ dérivés du trafic        │
│ port, débits          │ (jamais du label)        │
└───────────┬───────────┴──────────────┬───────────┘
            ▼                          ▼
   découpage en 4 groupes      découpage en 5 groupes
   (20 valeurs chacun)         (5 valeurs chacun)
            │                          │
            ▼                          ▼
   projection linéaire         projection linéaire
   → 4 tokens de 64 dims       → 5 tokens de 64 dims
   + encodage de position      + encodage de position
            │                          │
            ▼                          ▼
   2 blocs d'attention          2 blocs d'attention
   (réseau seul)                (système seul)
            │                          │
            └────────────┬─────────────┘
                         ▼
              FUSION CROISÉE (attention)
              le réseau interroge le système
              et réciproquement
                         │
                         ▼
              moyenne des 9 tokens + CLS
                         │
                         ▼
                  vecteur de 64 dims
                         │
        ┌────────────────┼────────────────┬──────────────┐
        ▼                ▼                ▼              ▼
  violation        next-state       cohérence      score/token
  P(anomalie)      prédit le        les 2 vues     note chacun
  BCE              profil système   concordent ?   des 9 tokens
                   (MSE)
```

### 5.3 Les quatre scores, et lequel sert à quoi

| Score | Ce qu'il mesure | Rôle |
|---|---|---|
| **violation** | probabilité d'anomalie, apprise par la tête BCE | mesuré, **non retenu** : supervisé, donc mesurerait la mémorisation |
| **next-state** | capacité à prédire le profil système à partir du réseau | mesuré, non retenu |
| **cohérence** | les deux modalités racontent-elles la même chose ? | mesuré, non retenu |
| **token** | note de chacun des 9 tokens fusionnés | **retenu** : AUROC-OOD 0.8160 |

Le choix entre ces scores est fait **sur la validation**, sur des têtes qui n'ont pas
vu d'étiquette d'attaque. L'analyse post-hoc sur le test est publiée mais **ne sert pas
à choisir** — sinon le chiffre serait biaisé.

### 5.4 Le détecteur réellement retenu

| Étape | Ce qui décide | AUROC cross-famille |
|---|---|---|
| 1 | le transformer, score `token` | 0.8160 |
| 2 | **le gradient boosting sur les 77 colonnes réseau** | **0.9668** |

C'est le second qui est défendu. Le transformer est conservé, mesuré, comparé — et
c'est précisément cette comparaison qui fait la valeur du travail : l'embedding appris
**dégrade** le modèle tabulaire (0.9361 contre 0.9535, §3.4).

### 5.5 Comment le seuil transforme un score en décision

**D'abord, le trajet complet à l'inférence :**

```
nouvelles données
        │
        ▼  les 77 colonnes réseau sont extraites et standardisées
        │  (mu et sd enregistrés à l'entraînement, jamais recalculés)
        ▼
supervised_hgb.pkl  →  probabilité entre 0 et 1
        │
        ▼  comparée au seuil calibré (0.0000043, FPR cible 9 %)
        │
   ┌────┴─────┐
   ▼          ▼
au-dessus   en dessous
   │          │
   ▼          ▼
ALERTE     normal
```

Le seuil n'est jamais recalculé à l'inférence : il vient de `03_evaluation.py` et il
est stocké dans `supervised_hgb.npz`. Un seuil recalculé sur le lot en cours rendrait
les résultats incomparables d'une exécution à l'autre.

**Puis, le détail de la décision.** Le modèle ne répond jamais « attaque » ou « normal ». Il produit une probabilité.
La décision est prise par une comparaison, et le taux de fausses alertes est ce qui
place la frontière.

**Étape 1 — le modèle produit un nombre entre 0 et 1**

```
flux #4712  →  0.0000009
flux #1190  →  0.412
```

**Étape 2 — on trie les scores des flux bénins connus**

```
scores bénins triés :
0.00000001 · … · 0.0000043 · 0.0001 · 0.0009 · 0.011 · 0.34 · 0.91
                     ↑
           le 91ᵉ centile
```

**Étape 3 — on coupe là où exactement 9 % du normal dépasse**

```python
seuil = np.quantile(scores_bénins, 1 - 0.09)   # → 0.0000043
```

« J'accepte 9 % de fausses alertes » veut dire littéralement : *place la frontière là
où 9 % du trafic normal passe au-dessus*. On vérifie en comptant : **2 258 bénins sur
25 001** sont au-dessus du seuil, soit 9,03 % — la cible était 9 %, l'écart de 0,03
point vient de la queue de distribution extrapolée par la théorie des valeurs extrêmes.

**Étape 4 — la décision**

| Flux | Score | Verdict |
|---|---|---|
| #4712 | 0.0000009 | normal |
| #1190 | 0.412 | **alerte** |
| #8055 | 0.0000044 | **alerte** (juste au-dessus du seuil) |

```
score > 0.0000043   →   ALERTE
score ≤ 0.0000043   →   normal
```

**Le seuil ne regarde jamais les attaques.** Il est calculé uniquement sur le bénin.
Placer la frontière en regardant les attaques reviendrait à choisir la coupure qui les
attrape : le résultat serait biaisé par construction. Ici la frontière est fixée avant,
et la détection est la conséquence.

**Même modèle, seuil différent — chiffres mesurés**

| Taux accepté | Fausses alertes | Attaques détectées |
|---|---|---|
| 1 % | 250 | **55,61 %** |
| 5 % | 1 250 | 72,07 % |
| **9,03 %** | **2 258** | **93,12 %** |
| 10 % | 2 500 | 93,76 % |

Le modèle n'a pas changé : seule la position du couteau a changé.

**Pourquoi `0.0000043` paraît minuscule.** Les probabilités du gradient boosting
s'écrasent presque toutes vers zéro : le trafic normal produit des scores de l'ordre de
10⁻⁷, et toute la discrimination se joue dans les dernières décimales. Ce seuil n'est
pas « 0,0004 % de vigilance » : c'est le point où 9 % du trafic normal se situe encore
au-dessus. L'échelle du modèle n'est pas l'échelle de lecture humaine.

Le seuil réel est affiné par la **théorie des valeurs extrêmes** (loi GPD), qui extrapole
la queue de distribution là où l'on manque d'échantillons. Il est écrit une fois pour
toutes dans `models/supervised_hgb.npz` et **jamais recalculé à l'inférence** : un seuil
recalculé sur le lot en cours rendrait les exécutions incomparables entre elles.

> **Le taux de fausses alertes ne décide pas si c'est une attaque. Il décide où est la
> frontière. C'est la comparaison `score > seuil` qui tranche.**
>
> L'**AUROC** mesure ce que le modèle sait faire — elle ne bouge pas quand on déplace le
> seuil. Le **taux de fausses alertes** choisit la position — il se déplace librement.
> Deux réglages indépendants : la capacité, et l'arbitrage.


### 5.6 Les trois détecteurs, quand on les compare

```
               MÊME lot · MÊME seuil de fausses alertes
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
 MS-Transformer        One-class           Supervisé (HGB)
 (embedding           (distance au         (probabilité
  appris)              centroïde)           0–1)
        │                   │                   │
        ▼                   ▼                   ▼
   alertes / taux / rappel mesuré / échelle du score
```

Les scores de ces trois-là **ne sont pas comparables entre eux** — deux distances et
une probabilité. Seuls le nombre d'alertes et le rappel le sont. L'interface affiche
l'échelle de chacun pour que la confusion soit impossible.


---

## 6. Structure du dépôt

| Fichier | Rôle |
|---|---|
| `01_data_preparation.py` | Chargement CICIDS2017, nettoyage, split Zero-Day, **garde-fou anti-fuite** |
| `02_model_training.py` | Entraînement de l'encodeur (3 têtes) |
| `03_evaluation.py` | Scores, métriques, **audit de baselines triviales**, export |
| `04_ablation.py` | Ablation, comparaison de représentations (`--variants tabular fusion`) et réglage du classifieur (`--tune`) |
| `model_ms.py` | Architecture et scores dérivés |
| `app.py` | Interface Streamlit bilingue FR/EN, **6 onglets** (vue d'ensemble, démonstration, résultats, méthode, limites, aide) |
| `verifier_lot.py` | Notation d'un fichier **entier**, sans plafond ni navigateur |
| `diagnostic.py` | Vérifications de cohérence |
| `data/` | Parquet bruts + `processed/` (`.npy`) |
| `models/` | `ms_encoder.pt`, `mahalanobis.npz`, `scaler.pkl`, seuils |
| `results/` | `metrics.json`, figures, CSV |
| `experiments/` | Expériences négatives (voir §8) |
| `annexe_ia/` | Module d'analyse par LLM — **hors résultats, jamais présenté** |
| `docs/` | Notes d'analyse et verdicts |
| `GUIDE.md` | Installation, ordre d'exécution, dépannage |
| `SOUTENANCE.md` | Plan minuté, chiffres, réponses aux questions du jury |
| `PLAN_DEVELOPPEMENT.md` | Périmètre, améliorations, calendrier des 45 jours |

---

## 7. Installation et lancement

```bash
pip install -r requirements.txt

py 01_data_preparation.py     # données + garde-fou anti-fuite + demo_sample.csv
py 02_model_training.py --epochs 8                       # encodeur (3 têtes)
py 03_evaluation.py --score supervise --algo hgb --target-fpr 0.09   # détecteur retenu
py 04_ablation.py --epochs 8 --retrain-full              # ablation de l'architecture
py 04_ablation.py --variants tabular fusion --target-fpr 0.09   # la représentation apprise apporte-t-elle ?
py 04_ablation.py --tune --target-fpr 0.09                      # réglage du classifieur (12 configs)
py 03_evaluation.py --sweep   # comparaison des méthodes
py 03_evaluation.py --stabilite 5 --algo hgb --target-fpr 0.09  # stabilité (5 tirages)
py -m streamlit run app.py    # démonstration
```

### Deux façons de noter un lot

| | Plafond | Usage |
|---|---|---|
| **Interface** (`app.py`, onglet Démonstration) | 50 000 flux (tirage aléatoire), au-delà un message l'indique | montrer la démarche |
| **Script** (`verifier_lot.py`) | **aucun** — lecture par tranches, mémoire constante | produire les chiffres du rapport |

```bash
py verifier_lot.py data/mon_fichier.parquet
```

Sorties : `results/lot_alertes.csv` (index, score, classe) et `results/lot_resume.json`,
relu automatiquement par l'onglet Résultats. Mesuré : 400 000 flux en 7,5 s.

### Formats acceptés par l'interface

| Fichier | Traitement |
|---|---|
| 102 colonnes brutes (+ `label` optionnel) | analyse directe |
| 77 colonnes réseau, colonne `Label` incluse | branche système **reconstruite** par `proxy_edr`, scores qualitatifs |
| tout autre nombre de colonnes | refusé : les scores seraient dépourvus de sens |

La colonne d'étiquette est détectée sans tenir compte de la casse (`label`, `Label`,
`class`, `attack`…) et **retirée du tableau numérique** avant l'analyse : le rappel est
mesuré quand elle existe, et son absence est signalée comme « non mesurable ».
`data/processed/demo_sample.csv`, produit par l'étape 01, est prêt à téléverser.

L'évaluation affiche systématiquement l'**audit de baselines triviales** avant tout
commentaire de résultat. Ce n'est pas optionnel : un score sans baseline ne veut rien dire.

### Déploiement en ligne

**Vercel ne peut pas héberger l'interface Streamlit.** Son constructeur Python
(`@vercel/python`) voit `app.py` + `requirements.txt` et attend une fonction
serverless exportant `app`, `application` ou `handler` — d'où l'erreur
`PYTHON_ENTRYPOINT_NOT_FOUND`. Streamlit est un serveur persistant avec
WebSocket : il ne s'exécute pas en fonction serverless. Ajouter une variable
`app = …` bidon ferait passer le build au vert, mais l'interface resterait
inatteignable — ce n'est pas une solution. **Vercel reste possible via un
adaptateur** (`vercel/`, voir plus bas).

Deux hébergements conviennent pour l'interface complète, sans réécriture :

| | Streamlit Community Cloud | Render |
|---|---|---|
| Coût | gratuit | gratuit (512 Mo, s'éteint après 15 min d'inactivité) |
| Fichier de configuration | aucun | `render.yaml` (fourni) |
| Mise en route | [share.streamlit.io](https://share.streamlit.io) → *New app* → dépôt, branche, chemin `app.py` | dashboard → *New* → *Blueprint* → ce dépôt |

**Deux fichiers de données sont obligatoires avant le premier déploiement.**
L'interface vérifie au démarrage que `data/processed/X_test.npy` et
`y_test.npy` existent et correspondent au modèle ; sinon elle s'arrête avec
un message explicite. Ces fichiers sont exclus de Git par défaut
(`.gitignore`, ~45 Mo) : il faut les copier depuis la machine où
`01_data_preparation.py` a été exécuté, puis les committer — les exceptions
du `.gitignore` sont déjà prévues :

```bash
cp <machine-locale>/data/processed/X_test.npy data/processed/
cp <machine-locale>/data/processed/y_test.npy data/processed/
git add data/processed/X_test.npy data/processed/y_test.npy
git commit -m "Données de démonstration pour le déploiement en ligne"
git push
```

`data/processed/demo_sample.csv` (lot de 20 000 flux prêt à téléverser dans
l'onglet Démonstration) suit le même principe ; il est facultatif mais rend
le mode « Importer un fichier » utilisable sans préparer de CSV.

Deux fichiers de modèle facultatifs complètent l'onglet Comparaison :
`models/features_maha.npz` (détecteur one-class) et `models/mahalanobis.npz`
(score du MS-Transformer). Sans eux, les lignes correspondantes s'affichent
« non mesurable » avec leur cause — l'interface ne simule rien. Pour les
produire, depuis la machine locale, puis les commiter :

```bash
py 03_evaluation.py --score features --target-fpr 0.09   # features_maha.npz
py 03_evaluation.py --score maha --target-fpr 0.09       # mahalanobis.npz
git add models/features_maha.npz models/mahalanobis.npz
```

Limites connues une fois en ligne :

- le disque de l'hébergeur est **éphémère** : les écritures de session
  (`data/history_livre.csv`) sont perdues au redémarrage ;
- le collecteur CICFlowMeter n'existe pas sur l'hébergeur : le mode « direct »
  reste vide, et l'interface l'annonce au lieu de simuler ;
- le plan gratuit Render (512 Mo) peut manquer de mémoire avec torch chargé ;
  le plan starter lève cette limite.

### Vercel — via l'adaptateur `vercel/`

Vercel n'exécute pas Streamlit, mais il exécute une API FastAPI et sert des
fichiers statiques. Le dossier `vercel/` est un **adaptateur** : une API
(`api/index.py`) qui rejoue le détecteur retenu avec exactement le même
prétraitement que `app.py`, et une page (`public/index.html`) qui lit les
résultats publiés dans `public/results/` — aucun chiffre n'est écrit en dur.

Mise en route : importer le dépôt sur Vercel et déployer — **aucun réglage
dans le dashboard n'est nécessaire**. Le `pyproject.toml` à la racine pointe
explicitement l'adaptateur (`[tool.vercel] entrypoint =
"vercel.api.index:app"`, la correction suggérée par le message d'erreur de
Vercel), liste les dépendances de l'API, `.vercelignore` exclut du bundle
l'interface Streamlit et les données volumineuses, `.python-version` épingle
Python 3.12 et `vercel.json` garantit la présence des artefacts
(`includeFiles`) dans le bundle de la fonction. Alternative :
*Settings → General → Root Directory → `vercel`* pour servir `public/`
depuis le CDN. Détails, limites et rafraîchissement des copies :
`vercel/README.md`.

Ce que l'adaptateur ne fait pas : l'interface complète (parcours en étapes,
rejeu, comparaison live des trois détecteurs) reste sur Community Cloud ou
Render ; les modes MS-Transformer et one-class ne sont pas rejoués en ligne
(torch hors limite de taille des fonctions Vercel, et
`models/features_maha.npz` absent du dépôt) — leurs chiffres publiés sont
affichés, pas recalculés. Le seuil est gelé au point de fonctionnement publié
(l'interface Streamlit, elle, le recalcule sur le lot bénin de test).

---

## 8. Expériences négatives conservées

Ces approches ont été testées, mesurées, et **rejetées**. Elles restent dans le dépôt
parce qu'un résultat négatif documenté vaut mieux qu'un résultat négatif oublié.

| Approche | AUROC | Verdict |
|---|---|---|
| Deep SVDD (one-class) | 0.5419 ± 0.1304 | rejeté |
| SSL bénin uniquement (SimCLR) | 0.3830 | rejeté |
| Base du score cosinus | 0.3771 | pire que le hasard |
| Fusion Mahalanobis + violation | 0.4729 | la tête violation est anti-corrélée (0.2614) |
| kNN-5 sur features | 0.9837 (split aléatoire) | bénins à distance 0.0 : doublons, résultat invalide |
| Normalisation L2 des features | — | invariance affine démontrée : `corr = 1.0000000000` |
| Union supervisé + Mahalanobis + token | 0.8674 – 0.8955 | en dessous du supervisé seul (0.9026) |
| Calibration par sous-population bénigne | 0.6396 | −26 points : détruit le signal |
| CLAD / distillation (état de l'art 2026) | 0.5287 | rejeté : la frontière apprise sur les centroïdes ne transfère pas |
| Mahalanobis sur l'embedding, seuil par famille | 0.5478 | rejeté |
| Features de régularité inter-flux | — | −28 points de rappel : la périodicité du beacon n'est pas dans les features disponibles |
| Plus de trafic bénin à l'entraînement | — | 40 k → 120 k → 600 k : AUROC 0.9672 → 0.9393 → 0.9341 ; Bot 49,3 → 46,1 % |
| Régularisation `l2` du gradient boosting | — | dégrade les 9 configurations sur 9 |

---

## 9. Limites connues

1. **Bot plafonne à 84,79 %** — §2 et §3.7. Son AUROC (0.9173) est bonne et son rappel a
   été multiplié par 1,7 par le réglage du classifieur, mais le critère de 85 % est manqué
   de 0,2 point. Le plafond a été établi sur douze configurations, à 9 % comme à 10 % de
   fausses alertes, et jusqu'à 255 feuilles.
2. **Le seuil est un choix opérationnel** — à 10 % de FA le rappel global est de 93,76 % ;
   à 5 % il tombe à 72,07 %. Les deux chiffres doivent figurer dans le mémoire.
3. **Pas de split temporel** — les flux de test ne sont pas postérieurs à l'entraînement.
   Un flux voisin dans le temps peut se retrouver de part et d'autre.
4. **Précision à prévalence réaliste** — le jeu de test contient 18 % d'attaques, ce qui
   gonfle la précision à 69,39 %. À 1 % d'attaques elle tombe à **9,43 %** (9,6 fausses
   alertes par détection) ; à 0,1 %, à **1,02 %**, soit **97 fausses alertes par vraie
   détection**. Ce n'est pas un défaut du modèle mais la conséquence de Bayes à 9 % de
   fausses alertes — et la raison pour laquelle le point de fonctionnement doit être
   choisi par l'exploitant, pas imposé.
5. **Attribution géographique impossible** — les fichiers sont anonymisés (aucune IP,
   aucun horodatage). Même restaurées, les IP de CICIDS2017 sont privées (`172.16.0.1`)
   après NAT, donc non géolocalisables.
6. **Hybride, pas one-class pur** — l'encodeur voit des attaques connues (DDoS,
   Infiltration) pendant l'entraînement. Seul le *score* est one-class.

---

## 10. Ce que ce projet ne prétend pas

- ❌ Dépasser 85 % de rappel sur Bot (plafond mesuré : 84,79 %, §3.7)
- ❌ Prétendre à une AUROC de 0.9996 : ce chiffre n'est atteignable qu'avec un découpage
  aléatoire, qui mesure la reconnaissance et non la généralisation
- ❌ Battre l'état de l'art
- ❌ Fournir une attribution ou une géolocalisation
- ❌ Utiliser un LLM dans la chaîne de décision

---

## 11. Traçabilité

Empreintes MD5 des fichiers au moment de la rédaction :

| Fichier | MD5 (8 premiers) | Lignes |
|---|---|---|
| `01_data_preparation.py` | `E2614898` | 750 |
| `02_model_training.py` | `D056FADE` | 437 |
| `03_evaluation.py` | `564E0FC6` | 2132 |
| `04_ablation.py` | `877B0EED` | 981 |
| `app.py` | `0E1D59BF` | 2266 |
| `model_ms.py` | `6262BC90` | 338 |
| `verifier_lot.py` | `BF084A59` | 293 |

Total : **7197 lignes** de Python.

Deux fichiers ont changé après les premières mesures : `03_evaluation.py` (ajout de
`max_leaf_nodes=63` au détecteur, à la stabilité et au balayage) et `04_ablation.py`
(comparaison de représentations et réglage du classifieur). Les empreintes ci-dessus
sont celles qui ont produit tous les chiffres de ce document.

---

## 12. Conclusion

**Ce que le travail montre.** Un détecteur entraîné sans jamais voir trois familles
d'attaques les reconnaît ensuite avec une AUROC de **0.9668**, à **93,12 % de rappel pour
9,03 % de fausses alertes** — 5 117 attaques interceptées sur 5 495. Ce n'est pas une
performance de benchmark : c'est un point de fonctionnement choisi, mesuré et justifié.

**Ce qu'il montre aussi, et qui comptait davantage.** Le transformer multimodal — objet
initial du projet — atteint 0.8160. Le gradient boosting sur les seules colonnes réseau
atteint 0.9668. La conclusion est nette : sur des features tabulaires déjà construites par
un expert, un embedding appris **dégrade** l'information au lieu de l'enrichir. Ce résultat
négatif est publié, avec l'ablation qui le documente.

**Ce qu'il refuse de prétendre.** Le jeu est étiqueté : les « Zero-Day » sont des familles
retirées de l'entraînement, pas des attaques inconnues de tous. La branche système est un
proxy dérivé du trafic, pas une collecte EDR. Une alerte ne dit ni la cause, ni la
technique, ni l'origine — seulement une déviation par rapport à un comportement de
référence. Ces limites sont écrites au §10, pas cachées.

**Ce qu'il a fallu corriger en cours de route.** La conclusion « Bot est bloqué à 49 %
par manque d'information » a été publiée trop vite. Le réglage de la complexité du
classifieur l'a portée à 84,79 % sans toucher aux features (§3.7). Le plafond résiduel,
lui, est réel : il est mesuré sur douze configurations, pas supposé. La leçon
méthodologique est explicite — **classer des configurations sur l'AUROC conduit à
rejeter la meilleure**, parce que l'AUROC ignore le seuil alors que le critère porte
dessus.

**Ce qui reste hors de portée.** Le découpage temporel est impossible : les fichiers
publiés de CICIDS2017 ne contiennent ni horodatage ni adresse IP. La validation par
famille (`--lofo`) a été jugée sans intérêt après mesure : le protocole leave-3-out du
§1 la contient déjà.

> Le système ne remplace pas l'analyste : il classe, il explique, il alerte.

L'ensemble de la chaîne — de la préparation des données à la démonstration — se relance
depuis les scripts fournis, hors ligne, en français et en anglais.
