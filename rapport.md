# Rapport : Estimation du prix/nuit d’une annonce Airbnb en Île-de-France

## 1. Résumé exécutif
![application](image/Image%20collée.png)
**But :**  
Estimer le prix/nuit d’une annonce Airbnb en Île-de-France à partir de caractéristiques simples (localisation, type de logement, activité, etc.).

**Données :**  
- Nombre d’annonces initiales : 84 055  
- Nombre de variables : 18  

**Nettoyage & cadrage :**  
- Filtrage sur Paris/Île-de-France à partir des coordonnées (latitude/longitude)  
- Suppression des lignes sans prix (indispensable pour l’apprentissage)  
- Détection/traitement des valeurs extrêmes : méthode statistique IQR → seuil “upper fence” = 536,5 €, conservant 91,6 % des annonces et écartant le segment luxe très atypique (8,4 %)  

**Jeu final de travail :**  
- Après filtrages et sélection des colonnes utiles : 49 446 lignes × 11 colonnes  

**Modèles testés :**  
- Baseline “médiane”  
- Régression linéaire  
- XGBoost (arbres de décision boostés)  

**Validation :**  
- Découpe géographique (GroupKFold) pour éviter la fuite d’information liée à la proximité spatiale  

**Modèle retenu :**  
- XGBoost + ingénierie de variables (distance au centre, taux d’occupation, transformations log, encodage local “grille × type”)  

**Performances (jeu de test, cible reconvertie en euros) :**  
| Métrique | Valeur |
|----------|--------|
| RMSE (erreur quadratique moyenne) | ≈ 86 € |
| MAE (erreur absolue moyenne) | ≈ 61 € |
| R² (part de variance expliquée) | ≈ 0,41 |

**Lecture :**  
- L’erreur moyenne absolue de ~61 € est cohérente avec un marché dispersé et de nombreux studios/2 pièces  

**Interface :**  
- Application Streamlit qui charge le modèle et les artefacts de prétraitement  
- Reconstruit exactement les variables et prévoit un prix/nuit  

**Limites connues :**  
- Le modèle n’est pas destiné à fixer un prix « légal » ni à évaluer la conformité réglementaire  
- Il n’intègre pas les règles locales (n° d’enregistrement, quota de nuitées, fiscalité)  
- Il n’infère pas de données personnelles  
- C’est un outil d’aide à l’estimation, à utiliser avec prudence, notamment pour les annonces premium/luxe  

## 2. Données et périmètre

**Source :**  
- Jeu *listings* ([Airbnb – Paris](https://insideairbnb.com/fr/get-the-data/))

### 2.1 Nettoyage et préparation des données 
**Variables de départ (18) :**  
- Identifiants, titres, quartier  
- Latitude / Longitude  
- `room_type`, `price`, `minimum_nights`  
- `number_of_reviews`, `reviews_per_month`  
- `calculated_host_listings_count`, `availability_365`  
- … et autres variables pertinentes
  
| #  | Column                          | Non-Null Count | Dtype   |
|----|---------------------------------|----------------|---------|
| 0  | id                              | 84 055         | int64   |
| 1  | name                            | 84 055         | object  |
| 2  | host_id                         | 84 055         | int64   |
| 3  | host_name                       | 84 031         | object  |
| 4  | neighbourhood_group             | 0              | float64 |
| 5  | neighbourhood                   | 84 055         | object  |
| 6  | latitude                        | 84 055         | float64 |
| 7  | longitude                       | 84 055         | float64 |
| 8  | room_type                       | 84 055         | object  |
| 9  | price                           | 53 963         | float64 |
| 10 | minimum_nights                  | 84 055         | int64   |
| 11 | number_of_reviews               | 84 055         | int64   |
| 12 | last_review                     | 64 498         | object  |
| 13 | reviews_per_month               | 64 498         | float64 |
| 14 | calculated_host_listings_count  | 84 055         | int64   |
| 15 | availability_365                | 84 055         | int64   |
| 16 | number_of_reviews_ltm           | 84 055         | int64   |
| 17 | license                         | 66 434         | object  |


**Cadrage géographique :**  
- Vérification que les points sont en Île-de-France via les coordonnées  
- Seules ces annonces sont conservées

**Retirer les colonnes inutiles**
```python 
supcolonnes=["id", "host_id", "host_name", "name", "license", "neighbourhood_group", "last_review"]
data.drop(columns=supcolonnes,inplace=True)
```
| neighbourhood    | latitude  | longitude  | room_type       | price  | minimum_nights |
|-----------------|-----------|-----------|----------------|--------|----------------|
| Observatoire     | 48.83191 | 2.3187   | Entire home/apt | 135.0  | 2              |
| Hôtel-de-Ville   | 48.85247 | 2.35835  | Entire home/apt | 114.0  | 1              |
| Hôtel-de-Ville   | 48.85909 | 2.35315  | Entire home/apt | 149.0  | 10             |


| number_of_reviews | reviews_per_month | calculated_host_listings_count | availability_365 | number_of_reviews_ltm |
|-----------------|-----------------|-----------------|-------------------------------|----------------|
|7                | 0.08            | 1                             | 355            | 3                    |
|452              | 2.32            | 1                             | 69             | 48                   |
|380              | 2.20            | 1                             | 197            | 25                   |
|5                | 0.03            | 1                             | 0              | 0                    |
|0                | NaN             | 1                             | 358            | 0                    |

**Dimension du dataset**
Après filtrage et nettoyage, le jeu de données final contient **84 055 lignes × 11 colonnes**.

```python 
    print("la dimenssion du dataset est de ",data.shape)
    # verification des valeurs manquantes
    print(data.isnull().sum())

    #verification des valeurs manquantes aprés le nettoyage
    print(data.isnull().sum())
    #verification de types des colonnes
    data.dtypes
```
| Column                          | Non-Null Count | Valeurs manquantes |
|---------------------------------|----------------|------------------|
| neighbourhood                   | 84 055         | 0                |
| latitude                        | 84 055         | 0                |
| longitude                       | 84 055         | 0                |
| room_type                       | 84 055         | 0                |
| price                           | 53 963         | 0                |
| minimum_nights                  | 84 055         | 0                |
| number_of_reviews               | 84 055         | 0                |
| reviews_per_month               | 64 498         | 0                |
| calculated_host_listings_count  | 84 055         | 0                |
| availability_365                | 84 055         | 0                |
| number_of_reviews_ltm           | 84 055         | 0                |

**Valeurs manquantes :**  
- `price` (≈ 30 092 valeurs manquantes) → impossible de modéliser sans cible → lignes supprimées  
- `reviews_per_month` (≈ 19 557 valeurs manquantes) → conservée, transformation `log1p` appliquée (tolère les zéros)  

---

## 3. Analyse exploratoire & traitement des extrêmes

### 3.1 Distribution du prix
- Fortement asymétrique : majorité des prix < 300–400 €  
- Queue à droite : quelques biens à plusieurs milliers d’euros  

### 3.2 Seuils étudiés
- Seuils arbitraires observés : 300 €, 500 €, 800 €, 1 000 €  
- Seuil statistique via IQR (Q1–Q3) :  
  - `upper fence = Q3 + 1,5 × IQR = 536,5 €`  
  - 91,6 % des annonces ≤ 536,5 €  
  - 8,4 % > 536,5 € (annonces « luxe » atypiques)

**Décision :**  
- Travailler sans ces 8,4 % pour obtenir un modèle représentatif du marché principal et plus stable  
- Les cas premium sont exclus du champ




---
