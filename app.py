# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# Chargement modèle & artefacts
# -----------------------------
@st.cache_resource
def load_bundle():
    modele = joblib.load("modele_xgb_final.joblib")
    artefacts = joblib.load("artefacts_pretraitement.joblib")
    return modele, artefacts

modele, artefacts = load_bundle()


# ---------------------------------
# Fonctions de feature engineering
# ---------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2.0)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2.0)**2
    return 2.0 * R * np.arcsin(np.sqrt(a))


def build_features(df_raw: pd.DataFrame, artefacts):
    """Reproduit le prétraitement utilisé pour l’entraînement."""
    df = df_raw.copy()

    # One-Hot Encoding identique (drop_first=True)
    df = pd.get_dummies(df, columns=["room_type", "neighbourhood"], drop_first=False, dtype=int)

    # Features géo
    lat0, lon0 = artefacts["centre_paris"]
    df["distance_centre_km"] = haversine_km(df["latitude"], df["longitude"], lat0, lon0)

    # Taux d’occupation approx
    df["taux_occupation"] = 1.0 - (df["availability_365"] / 365.0)

    # Logs sur variables asymétriques
    for col in ["number_of_reviews", "reviews_per_month", "calculated_host_listings_count", "minimum_nights"]:
        df[f"log1p_{col}"] = np.log1p(df[col].clip(lower=0))

    # Encodage cible local (prix moyen par grille x type) — appris sur TRAIN
    lat_g = (df["latitude"] * 100).round().astype(int)
    lon_g = (df["longitude"] * 100).round().astype(int)
    grille = (lat_g.astype(str) + "_" + lon_g.astype(str)).values

    # Récupérer la catégorie room_type texte (présente dans df_raw)
    room_series = df_raw["room_type"].values

    cles = list(zip(grille, room_series))
    prix_moy = artefacts["prix_moy_grille_type"]      # dict/Series (grille, room_type) -> prix moyen
    prix_global = artefacts["prix_global"]

    df["prix_moyen_grille_type"] = [prix_moy.get(c, prix_global) for c in cles]

    # Réindexer exactement sur les colonnes attendues par le modèle
    cols = artefacts["colonnes_features"]
    df = df.reindex(columns=cols, fill_value=0)

    return df



# Préparer l’interface

st.set_page_config(page_title="Prix Airbnb – Paris", page_icon="🏠", layout="centered")
st.title(" Prédicteur de prix Airbnb – Paris")
st.caption("Modèle XGBoost entraîné sur ton dataset nettoyé (Paris).")

with st.sidebar:
    st.header("Paramètres généraux")
    st.markdown("- Les coordonnées doivent être à Paris/IDF\n- Les champs numériques doivent être réalistes")
    st.divider()
    st.caption("Modèle : XGBoost (log-cible) + features géo & locales")
    st.caption("Fichiers : `modele_xgb_final.joblib`, `artefacts_pretraitement.joblib`")

# Options de sélecteurs (room types fixes ; quartiers extraits des colonnes dummies vues au train)
room_types = ["Entire home/apt", "Private room", "Shared room", "Hotel room"]

# On essaie d’extraire les quartiers vus au train depuis les colonnes dummies
neigh_cols = [c for c in artefacts["colonnes_features"] if c.startswith("neighbourhood_")]
neigh_opts = sorted([c.replace("neighbourhood_", "") for c in neigh_cols] + ["(Autre – saisie libre)"])

col1, col2 = st.columns(2)
with col1:
    latitude  = st.number_input("Latitude",  value=48.8566, step=0.0001, format="%.6f")
    room_type = st.selectbox("Type de logement", room_types, index=0)
    availability_365 = st.number_input("Disponibilité (jours/an)", min_value=0, max_value=365, value=150, step=1)
    minimum_nights   = st.number_input("Nuits minimales", min_value=1, value=3, step=1)

with col2:
    longitude = st.number_input("Longitude", value=2.3522, step=0.0001, format="%.6f")
    neighbourhood_choice = st.selectbox("Quartier / Arrondissement", neigh_opts, index=min(5, len(neigh_opts)-1))
    neighbourhood_other = st.text_input("Si 'Autre', préciser le quartier", value="")

    number_of_reviews = st.number_input("Nombre d’avis", min_value=0, value=15, step=1)
    reviews_per_month = st.number_input("Avis / mois", min_value=0.0, value=0.8, step=0.1, format="%.2f")
    calculated_host_listings_count = st.number_input("Nb d'annonces de l’hôte", min_value=0, value=1, step=1)

# Quartier retenu
neighbourhood = neighbourhood_other.strip() if neighbourhood_choice.startswith("(") else neighbourhood_choice

# Assemble une ligne brute
df_new = pd.DataFrame([{
    "latitude": latitude,
    "longitude": longitude,
    "room_type": room_type,
    "neighbourhood": neighbourhood,
    "availability_365": availability_365,
    "number_of_reviews": number_of_reviews,
    "reviews_per_month": reviews_per_month,
    "calculated_host_listings_count": calculated_host_listings_count,
    "minimum_nights": minimum_nights,
}])

st.divider()
if st.button("🔮 Prédire le prix / nuit", type="primary"):
    try:
        X_new = build_features(df_new, artefacts)
        y_pred_log = modele.predict(X_new)
        y_pred_eur = np.expm1(y_pred_log) if artefacts.get("utiliser_log_cible", True) else y_pred_log
        prix = float(np.round(y_pred_eur[0], 2))

        st.success(f"**Prix estimé : {prix:.2f} € / nuit**")
        with st.expander("Voir les données saisies"):
            st.dataframe(df_new, use_container_width=True)
        with st.expander("Vecteur de features (modèle)"):
            st.dataframe(X_new, use_container_width=True)
        # petite carte
        try:
            st.map(pd.DataFrame({"lat": [latitude], "lon": [longitude]}), size=100)
        except Exception:
            pass

    except Exception as e:
        st.error(f"Erreur de prédiction : {e}")
