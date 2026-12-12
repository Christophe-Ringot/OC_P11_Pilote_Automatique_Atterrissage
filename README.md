# Eagle-1 : pilote automatique d'atterrissage par apprentissage par renforcement

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-DQN_et_PPO-2E7D32)
![Gymnasium](https://img.shields.io/badge/Gymnasium-LunarLander--v3-0288D1)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-interface-FF4B4B?logo=streamlit&logoColor=white)

Agent qui **apprend seul à poser un module lunaire** dans un simulateur, par essais et
erreurs. Deux algorithmes, DQN et PPO, sont réglés puis comparés. Le meilleur est servi
par une API et visible dans une interface qui rejoue ses atterrissages.

> Projet 11 de la formation **AI Engineer** d'OpenClassrooms : « Entraînez votre agent
> RL ».
> Le scénario (entreprise spatiale AstroDynamics) est pédagogique.

## Sommaire

- [Contexte](#contexte)
- [Résultats](#résultats)
- [Démarche](#démarche)
- [Architecture](#architecture)
- [Structure du projet](#structure-du-projet)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Limites](#limites)
- [Pistes d'amélioration](#pistes-damélioration)

## Contexte

AstroDynamics veut automatiser l'atterrissage de son module Eagle-1, en douceur et avec le
moins de carburant possible. Le simulateur LunarLander-v3 sert de terrain d'entraînement.

| Élément         | Contenu                                                                |
| --------------- | ---------------------------------------------------------------------- |
| Ce que l'agent voit | 8 valeurs : position, vitesse, angle, rotation, contact des deux pieds |
| Ce qu'il peut faire | 4 actions : ne rien faire ou allumer un des 3 propulseurs          |
| Ce qu'il reçoit | des points s'il se pose bien, une pénalité s'il s'écrase ou consomme    |
| Objectif        | **200 points en moyenne** sur 100 parties                              |

## Résultats

| Agent                     | Récompense moyenne | Parties à 200 points ou plus | Parties jouées |
| ------------------------- | ------------------ | ---------------------------- | -------------- |
| Actions au hasard         | -169               | non mesuré                   | 10             |
| DQN, réglages par défaut  | -53 ± 128          | non mesuré                   | 50             |
| DQN réglé                 | 221 ± 125          | 80 %                         | 100            |
| **PPO réglé (retenu)**    | **236 ± 34**       | **95 %**                     | 100            |

**PPO est retenu pour sa régularité.** Les deux agents réglés dépassent 200 points en
moyenne, mais DQN rate parfois complètement son atterrissage : 3 parties sur 100 finissent
sous zéro, jusqu'à -654. La plus mauvaise partie de PPO reste à 22 points.

![Comparaison de DQN et PPO sur 100 parties](astrodynamics/dqn_vs_ppo_comparison.png)

## Démarche

Trois exercices préparent la mission, en allant du plus simple au plus complexe :

| Exercice | Sujet                                                  | Résultat                          |
| -------- | ------------------------------------------------------ | --------------------------------- |
| 1        | Découverte de CartPole avec des actions au hasard      | 12 à 36 points par partie         |
| 2        | Table de décision (Q-table) sur FrozenLake             | 74,6 % de réussite sur 500 parties |
| 3        | Réseau de neurones DQN codé avec PyTorch sur CartPole  | progression visible, environ 100 points en fin d'entraînement |

Pour la mission, chaque réglage est testé sur un budget court de 150 000 pas, en partant
des valeurs par défaut.

### Réglage de PPO

| Changement testé                                  | Récompense moyenne | Gardé |
| ------------------------------------------------- | ------------------ | ----- |
| Réglages par défaut                               | -58                | départ |
| Vision à plus long terme (`gamma`, `gae_lambda`)  | 37                 | oui   |
| Réseau plus grand (256 × 256)                     | 208                | oui   |
| Mises à jour plus courtes (`n_steps`, `n_epochs`) | -478               | non   |
| Un peu plus d'exploration (`ent_coef`)            | **255**            | oui   |

### Réglage de DQN

Pris un par un, les changements ont eu des effets irréguliers, de -53 à 107 points. La
version finale combine plusieurs d'entre eux : apprentissage plus rapide, réseau plus
grand, mises à jour plus fréquentes et exploration prolongée.

### Entraînement final

L'agent est évalué toutes les 10 000 étapes et la meilleure version est conservée.
L'entraînement s'arrête dès que la moyenne dépasse 230 points : après 80 000 pas pour DQN
et 110 000 pour PPO.

## Architecture

```mermaid
flowchart LR
    U[Utilisateur] --> S[Interface<br/>Streamlit]
    S -->|HTTP| A[API<br/>FastAPI]
    A --> P[Agent PPO]
    P <--> L[Simulateur<br/>LunarLander-v3]
    A --> D[(SQLite<br/>et animations GIF)]
```

L'interface ne contient aucune logique d'IA : elle affiche ce que l'API lui renvoie.

| Route                     | Rôle                                                    |
| ------------------------- | ------------------------------------------------------- |
| `GET /health`             | vérifier que l'API et le modèle sont prêts              |
| `POST /play`              | obtenir l'action choisie pour une situation donnée      |
| `POST /episodes`          | jouer une partie complète et l'enregistrer              |
| `GET /episodes`           | lister les parties                                      |
| `GET /episodes/{id}`      | afficher une partie pas à pas                           |
| `GET /episodes/{id}/gif`  | récupérer l'animation d'une partie                      |
| `POST /evaluate`          | évaluer l'agent sur 1 à 100 parties                     |
| `GET /stats/summary`      | obtenir les statistiques du tableau de bord             |

## Structure du projet

```text
├── exercice_01/                  # Découverte de l'environnement
├── exercice_02/                  # Q-table sur FrozenLake
├── exercice_03/                  # DQN sur CartPole
└── astrodynamics/                # Mission Eagle-1
    ├── main.ipynb                # Entraînement, réglages et comparaison
    ├── api/                      # API FastAPI
    ├── app/                      # Interface Streamlit
    ├── models/                   # Agents DQN et PPO entraînés
    ├── logs/                     # Suivi TensorBoard des entraînements
    ├── comparison_dqn_ppo.json   # Scores des 100 parties de chaque agent
    └── requirements.txt
```

## Installation

Prérequis : Python 3.11.

```bash
git clone https://github.com/Christophe-Ringot/OC_P11_Pilote_Automatique_Atterrissage.git
cd OC_P11_Pilote_Automatique_Atterrissage/astrodynamics

python -m venv .venv
.venv\Scripts\activate          # Linux / macOS : source .venv/bin/activate
pip install -r requirements.txt
```

Les agents entraînés sont inclus : aucun entraînement n'est nécessaire pour essayer
l'application.

## Utilisation

Depuis le dossier `astrodynamics/`, lancer l'API :

```bash
uvicorn api.main:app --port 8000
```

Puis l'interface, dans un second terminal :

```bash
streamlit run app/Home.py
```

L'interface s'ouvre sur <http://localhost:8501> et propose deux pages :

- **Rejouer une partie** : lance un atterrissage et affiche son animation.
- **Tableau de bord** : suit les scores et les actions choisies selon la situation.

La documentation interactive de l'API est sur <http://localhost:8000/docs>. Si l'API
tourne ailleurs, indiquer son adresse dans la variable d'environnement `API_URL`.

Pour ouvrir le notebook ou suivre les courbes d'entraînement :

```bash
pip install jupyterlab tensorboard
jupyter lab main.ipynb
tensorboard --logdir logs
```

## Limites

- **Un seul entraînement final par algorithme** : en apprentissage par renforcement, le
  résultat varie d'un essai à l'autre. L'avantage de PPO reste à confirmer sur plusieurs
  essais.
- **DQN proche du seuil** : le même agent a obtenu 195 points lors d'une autre série de
  100 parties, donc sous l'objectif de 200.
- **Réglages comparés sur 20 parties** : c'est peu, certains écarts peuvent venir du
  hasard.
- **Carburant non mesuré** : il compte dans la récompense, mais n'est pas suivi
  séparément.
- **Simulation simple** : en deux dimensions, sans vent ni panne de capteur.
- **Versions non figées** : `requirements.txt` ne fixe pas les numéros de version.
  Les agents ont été entraînés avec Stable-Baselines3 2.9.0 et Gymnasium 1.3.0.
- **Usage local** : l'API n'a ni authentification ni tests automatisés.

## Pistes d'amélioration

- Répéter les entraînements avec plusieurs graines aléatoires.
- Ajouter du vent et des perturbations dans le simulateur.
- Mesurer la consommation de carburant et la précision de l'atterrissage.
- Automatiser la recherche des réglages, par exemple avec Optuna.
- Figer les versions et fournir une image Docker.

## Auteur

**Christophe Ringot** : [GitHub](https://github.com/Christophe-Ringot) ·
[Hugging Face](https://huggingface.co/christophe-ringot)
