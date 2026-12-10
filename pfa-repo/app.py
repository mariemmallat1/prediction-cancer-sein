"""Dashboard interactif — prédiction du cancer du sein (Wisconsin).

Lancement :  streamlit run app.py
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

import modele as mdl

# ── Palette (validée pour le daltonisme : ΔE deutéranopie 15.7) ─────────────
ROSE = "#C2185B"        # Malin, cancers manqués, effets qui augmentent le risque
BLEU = "#2B7BB9"        # Bénin, fausses alertes, effets qui diminuent le risque
ENCRE = "#2D2A3E"       # textes
ENCRE_2 = "#6B6880"     # textes secondaires, axes
GRILLE = "#ECE6EC"
FOND_ROSE = "#FBEFF4"
ROSE_CLAIR = "#F3C6D7"

LIBELLES = {
    "mean concave points": "Points concaves (moyenne)",
    "worst radius": "Rayon (pire valeur)",
    "worst texture": "Texture (pire valeur)",
    "worst concave points": "Points concaves (pire valeur)",
    "worst symmetry": "Symétrie (pire valeur)",
}
AIDES = {
    "mean concave points": "Nombre moyen de portions concaves du contour des noyaux.",
    "worst radius": "Rayon des noyaux : moyenne des 3 plus grandes valeurs (en unités de l'image).",
    "worst texture": "Écart-type des niveaux de gris : moyenne des 3 plus grandes valeurs.",
    "worst concave points": "Points concaves : moyenne des 3 plus grandes valeurs.",
    "worst symmetry": "Symétrie des noyaux : moyenne des 3 plus grandes valeurs.",
}

st.set_page_config(page_title="Dépistage — cancer du sein", page_icon="🎗️", layout="wide")

st.markdown(f"""
<style>
  .block-container {{ padding-top: 2rem; }}
  h1, h2, h3 {{ color: {ENCRE}; }}
  .bandeau {{ border-left: 6px solid {ROSE}; background: {FOND_ROSE};
             padding: .9rem 1.2rem; border-radius: 8px; margin-bottom: 1rem; }}
  .verdict {{ border-radius: 10px; padding: 1rem 1.2rem; color: {ENCRE};
             border: 1px solid {GRILLE}; }}
  .verdict b.titre {{ font-size: 1.35rem; }}
  .verdict.malin {{ background: {FOND_ROSE}; border-left: 8px solid {ROSE}; }}
  .verdict.benin {{ background: #EEF4FA; border-left: 8px solid {BLEU}; }}
  div[data-testid="stMetric"] {{ background: #FFFFFF; border: 1px solid {GRILLE};
             border-radius: 10px; padding: .6rem .9rem; }}
</style>
""", unsafe_allow_html=True)


# ── Chargement (une seule fois par session serveur) ─────────────────────────
@st.cache_resource(show_spinner="Chargement du modèle…")
def charger_paquet() -> dict:
    return mdl.charger()


@st.cache_resource(show_spinner=False)
def explicateur(_paquet: dict):
    variables = _paquet["variables"]
    modele = _paquet["modele"]

    def proba_maligne(X):
        return modele.predict_proba(pd.DataFrame(X, columns=variables))[:, 0]

    masker = shap.maskers.Independent(_paquet["X_train"], max_samples=100)
    return shap.Explainer(proba_maligne, masker, feature_names=variables, seed=mdl.SEED)


paquet = charger_paquet()
VARS = paquet["variables"]
SEUIL_REF = paquet["seuil"]
X_train = paquet["X_train"]


def proba_malin(X: pd.DataFrame) -> np.ndarray:
    return paquet["modele"].predict_proba(X[VARS])[:, 0]


def mise_en_page(fig: go.Figure, hauteur: int = 320) -> go.Figure:
    fig.update_layout(
        height=hauteur, margin=dict(l=10, r=20, t=40, b=10),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(color=ENCRE, size=13),
        hoverlabel=dict(bgcolor="white", font_color=ENCRE),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    fig.update_xaxes(gridcolor=GRILLE, zerolinecolor=GRILLE, linecolor=GRILLE, tickfont_color=ENCRE_2)
    fig.update_yaxes(gridcolor=GRILLE, zerolinecolor=GRILLE, linecolor=GRILLE, tickfont_color=ENCRE_2)
    return fig


def compter(y_mal: np.ndarray, p_mal: np.ndarray, seuil: float) -> dict:
    pred = p_mal >= seuil
    vp = int((pred & (y_mal == 1)).sum())
    fn = int((~pred & (y_mal == 1)).sum())
    fp = int((pred & (y_mal == 0)).sum())
    vn = int((~pred & (y_mal == 0)).sum())
    return dict(vp=vp, fn=fn, fp=fp, vn=vn,
                rappel=vp / (vp + fn) if vp + fn else float("nan"),
                precision=vp / (vp + fp) if vp + fp else float("nan"),
                exactitude=(vp + vn) / len(y_mal))


def matrice_confusion(c: dict, titre: str) -> go.Figure:
    z = [[c["vp"], c["fn"]], [c["fp"], c["vn"]]]
    texte = [[f"{c['vp']}<br><sub>cancers détectés</sub>", f"{c['fn']}<br><sub>cancers manqués</sub>"],
             [f"{c['fp']}<br><sub>fausses alertes</sub>", f"{c['vn']}<br><sub>bénins confirmés</sub>"]]
    # Seules les cases d'erreur sont teintées (rose : cancer manqué, bleu : fausse alerte)
    fig = go.Figure()
    for i, ligne in enumerate(["Malin (réel)", "Bénin (réel)"]):
        for j, col in enumerate(["Prédit malin", "Prédit bénin"]):
            erreur = (i, j) in [(0, 1), (1, 0)]
            fond = (ROSE if i == 0 else BLEU) if erreur and z[i][j] else "#F7F5F8"
            fig.add_shape(type="rect", x0=j - .48, x1=j + .48, y0=1 - i - .46, y1=1 - i + .46,
                          fillcolor=fond, opacity=.16 if fond != "#F7F5F8" else 1,
                          line=dict(color=fond if fond != "#F7F5F8" else GRILLE, width=2))
            fig.add_annotation(x=j, y=1 - i, text=f"<b style='font-size:22px'>{texte[i][j].split('<br>')[0]}</b>"
                               f"<br>{texte[i][j].split('<br>')[1]}", showarrow=False, font=dict(color=ENCRE))
    fig.update_xaxes(tickvals=[0, 1], ticktext=["Prédit malin", "Prédit bénin"], range=[-.55, 1.55],
                     showgrid=False, zeroline=False, side="top")
    fig.update_yaxes(tickvals=[1, 0], ticktext=["Malin (réel)", "Bénin (réel)"], range=[-.55, 1.55],
                     showgrid=False, zeroline=False)
    mise_en_page(fig, 300)
    fig.update_layout(title=dict(text=titre, font=dict(size=14)), margin=dict(t=70))
    return fig


def graphe_shap(valeurs: np.ndarray, donnees: pd.Series, base: float, p: float) -> go.Figure:
    ordre = np.argsort(np.abs(valeurs))
    noms = [f"{LIBELLES[VARS[i]]} = {donnees.iloc[i]:.3g}" for i in ordre]
    v = valeurs[ordre]
    fig = go.Figure(go.Bar(
        x=v, y=noms, orientation="h",
        marker=dict(color=[ROSE if x > 0 else BLEU for x in v], line=dict(color="white", width=2)),
        text=[f"{x * 100:+.1f} pts" for x in v], textposition="outside",
        textfont=dict(color=ENCRE),
        hovertemplate="%{y}<br>Effet sur P(Malin) : %{x:+.3f}<extra></extra>",
    ))
    lim = max(np.abs(v).max() * 1.6, 0.05)
    fig.update_xaxes(range=[-lim, lim], title="Effet sur la probabilité de malignité (SHAP)",
                     zeroline=True, zerolinecolor=ENCRE_2, zerolinewidth=1)
    mise_en_page(fig, 300)
    fig.update_layout(
        title=dict(text=f"Contribution de chaque mesure — de {base:.0%} (patiente moyenne) à {p:.0%}",
                   font=dict(size=14)),
        showlegend=False)
    return fig


def jauge(p: float, seuil: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[1], y=[""], orientation="h", marker_color="#F1EDF2", hoverinfo="skip"))
    fig.add_trace(go.Bar(x=[p], y=[""], orientation="h", marker_color=ROSE if p >= seuil else BLEU,
                         hovertemplate=f"P(Malin) = {p:.1%}<extra></extra>"))
    fig.add_vline(x=seuil, line=dict(color=ENCRE, width=2, dash="dash"))
    fig.add_annotation(x=seuil, y=1, yref="paper", text=f"seuil {seuil:.3f}", showarrow=False,
                       yanchor="bottom", yshift=4, font=dict(color=ENCRE, size=12))
    fig.update_layout(barmode="overlay", showlegend=False)
    fig.update_xaxes(range=[0, 1], tickformat=".0%", showgrid=False)
    mise_en_page(fig, 130)
    fig.update_layout(margin=dict(l=10, r=20, t=34, b=10))
    return fig


# ── Barre latérale : le seuil gouverne toutes les pages ─────────────────────
if "seuil" not in st.session_state:
    st.session_state.seuil = round(SEUIL_REF, 3)

with st.sidebar:
    st.markdown("## Seuil de décision")
    st.slider("Alerte « Malin » si P(Malin) ≥", 0.01, 0.99, step=0.005, key="seuil", format="%.3f",
              help="Plus le seuil est bas, moins on manque de cancers, mais plus on émet de fausses alertes.")
    st.button(f"Revenir au seuil recommandé ({SEUIL_REF:.3f})",
              on_click=lambda: st.session_state.update(seuil=round(SEUIL_REF, 3)),
              width="stretch")
    st.caption(f"Seuil recommandé : choisi en validation croisée sur le train pour viser un rappel "
               f"Maligne ≥ {paquet['rappel_cible']:.2f}.")
    st.divider()
    st.markdown("**Modèle** : régression logistique (5 variables)")
    st.caption(f"Entraîné le {paquet['infos']['entraine_le'].replace('T', ' à ')} · "
               f"scikit-learn {paquet['infos']['scikit_learn']} · "
               f"{paquet['infos']['n_train']} patientes (train)")
    st.caption("Projet pédagogique : ce n'est pas un outil de diagnostic médical.")

seuil = st.session_state.seuil

st.title("Prédiction du cancer du sein")
st.markdown(
    f"<div class='bandeau'>Aide à la décision à partir de 5 mesures de biopsie "
    f"(<i>Breast Cancer Wisconsin</i>). Seuil actuel : alerte si <b>P(Malin) ≥ {seuil:.3f}</b>.</div>",
    unsafe_allow_html=True)

onglet_cas, onglet_seuil, onglet_lot, onglet_modele = st.tabs(
    ["🩺 Analyser une tumeur", "⚖️ Choisir le seuil", "📂 Prédictions par lot (CSV)", "ℹ️ Le modèle"])


# ── 1. Analyse d'un cas ─────────────────────────────────────────────────────
def appliquer_exemple():
    choix = st.session_state.exemple
    if choix.startswith("Valeurs médianes"):
        ligne = X_train.median()
    else:
        cible = 0 if "bénigne" in choix else 1
        p = paquet["proba_test"]
        idx = np.where(paquet["y_test_malin"] == cible)[0]
        # cas typique : le plus proche de la médiane des probabilités de sa classe
        i = idx[np.argmin(np.abs(p[idx] - np.median(p[idx])))]
        ligne = paquet["X_test"].iloc[i]
    for v in VARS:
        st.session_state[f"in_{v}"] = float(round(ligne[v], 4))


if f"in_{VARS[0]}" not in st.session_state:
    st.session_state.exemple = "Valeurs médianes du jeu d'entraînement"
    appliquer_exemple()

with onglet_cas:
    gauche, droite = st.columns([1, 1.6], gap="large")
    with gauche:
        st.subheader("Mesures de la tumeur")
        st.selectbox("Pré-remplir avec", ["Valeurs médianes du jeu d'entraînement",
                                           "Exemple de tumeur bénigne (jeu de test)",
                                           "Exemple de tumeur maligne (jeu de test)"],
                     key="exemple", on_change=appliquer_exemple)
        for v in VARS:
            lo, hi = float(X_train[v].min()), float(X_train[v].max())
            pas = 10 ** (np.floor(np.log10(hi - lo)) - 2)
            st.number_input(LIBELLES[v], min_value=0.0, step=float(pas), format="%.4f", key=f"in_{v}",
                            help=f"{AIDES[v]} Plage observée (train) : {lo:.3g} – {hi:.3g}.")
        cas = pd.DataFrame([{v: st.session_state[f"in_{v}"] for v in VARS}])
        hors = [LIBELLES[v] for v in VARS
                if not X_train[v].min() <= cas[v].iloc[0] <= X_train[v].max()]
        if hors:
            st.warning("Hors de la plage observée à l'entraînement : " + ", ".join(hors)
                       + ". La prédiction est moins fiable.")

    with droite:
        p = float(proba_malin(cas)[0])
        malin = p >= seuil
        st.subheader("Résultat")
        st.markdown(
            f"<div class='verdict {'malin' if malin else 'benin'}'>"
            f"<b class='titre'>{'⚠️ Suspicion de malignité' if malin else '✓ Probablement bénin'}</b><br>"
            f"Probabilité de malignité estimée : <b>{p:.1%}</b> "
            f"({'au-dessus' if malin else 'en dessous'} du seuil {seuil:.3f})</div>",
            unsafe_allow_html=True)
        st.plotly_chart(jauge(p, seuil), width="stretch", config={"displayModeBar": False})

        with st.spinner("Calcul des valeurs SHAP…"):
            sv = explicateur(paquet)(cas)
        st.plotly_chart(graphe_shap(sv.values[0], cas.iloc[0], float(sv.base_values[0]), p),
                        width="stretch", config={"displayModeBar": False})
        st.caption("Barre rose : la mesure **augmente** la probabilité de malignité ; barre bleue : elle la "
                   "**diminue**. Les effets s'additionnent depuis la probabilité d'une patiente moyenne. "
                   "1 pt = 1 point de pourcentage.")


# ── 2. Choix du seuil ───────────────────────────────────────────────────────
with onglet_seuil:
    source = st.radio("Évaluer le seuil sur",
                      [f"Jeu de test ({paquet['infos']['n_test']} patientes, jamais vu à l'entraînement)",
                       f"Validation croisée sur le train ({paquet['infos']['n_train']} patientes)"],
                      horizontal=True)
    if source.startswith("Jeu de test"):
        y_mal, p_mal = paquet["y_test_malin"], paquet["proba_test"]
    else:
        y_mal, p_mal = paquet["y_train_malin"], paquet["proba_train_cv"]

    c = compter(y_mal, p_mal, seuil)
    ref = compter(y_mal, p_mal, SEUIL_REF)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Cancers manqués", c["fn"], delta=c["fn"] - ref["fn"] or None, delta_color="inverse",
              help="Faux négatifs. Écart affiché par rapport au seuil recommandé.")
    k2.metric("Fausses alertes", c["fp"], delta=c["fp"] - ref["fp"] or None, delta_color="inverse",
              help="Faux positifs. Écart affiché par rapport au seuil recommandé.")
    k3.metric("Rappel Maligne", f"{c['rappel']:.1%}", help="Part des cancers détectés.")
    k4.metric("Précision Maligne", f"{c['precision']:.1%}" if not np.isnan(c["precision"]) else "—",
              help="Part des alertes qui sont de vrais cancers.")

    g, d = st.columns([1, 1.4], gap="large")
    with g:
        st.plotly_chart(matrice_confusion(c, f"Matrice de confusion — seuil {seuil:.3f}"),
                        width="stretch", config={"displayModeBar": False})
    with d:
        grille = np.round(np.arange(0.01, 0.991, 0.005), 3)
        courbes = pd.DataFrame([compter(y_mal, p_mal, t) for t in grille], index=grille)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=grille, y=courbes["fn"], name="Cancers manqués", mode="lines",
                                 line=dict(color=ROSE, width=2, shape="hv"),
                                 hovertemplate="Seuil %{x:.3f} : %{y} cancers manqués<extra></extra>"))
        fig.add_trace(go.Scatter(x=grille, y=courbes["fp"], name="Fausses alertes", mode="lines",
                                 line=dict(color=BLEU, width=2, shape="hv", dash="dot"),
                                 hovertemplate="Seuil %{x:.3f} : %{y} fausses alertes<extra></extra>"))
        fig.add_vline(x=seuil, line=dict(color=ENCRE, width=2))
        fig.add_vline(x=SEUIL_REF, line=dict(color=ENCRE_2, width=1, dash="dash"))
        fig.add_vline(x=0.5, line=dict(color=GRILLE, width=1))
        fig.add_annotation(x=seuil, y=1, yref="paper", text="seuil actuel", showarrow=False,
                           xanchor="left", xshift=4, font=dict(size=11, color=ENCRE))
        fig.update_xaxes(title="Seuil sur P(Malin)", range=[0, 1])
        fig.update_yaxes(title="Nombre de patientes", rangemode="tozero")
        mise_en_page(fig, 300)
        fig.update_layout(title=dict(text="Erreurs selon le seuil", font=dict(size=14)),
                          hovermode="x unified", margin=dict(t=70))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    st.caption(f"Trait plein : seuil actuel. Tirets : seuil recommandé ({SEUIL_REF:.3f}). "
               "Trait clair : seuil par défaut 0.5. Déplacez le curseur dans la barre latérale.")

    hist = go.Figure()
    for nom, cible, coul in (("Tumeurs malignes (réel)", 1, ROSE), ("Tumeurs bénignes (réel)", 0, BLEU)):
        hist.add_trace(go.Histogram(x=p_mal[y_mal == cible], name=nom, marker_color=coul, opacity=.75,
                                    xbins=dict(start=0, end=1, size=0.05),
                                    marker_line=dict(color="white", width=2)))
    hist.add_vline(x=seuil, line=dict(color=ENCRE, width=2))
    hist.update_layout(barmode="overlay")
    hist.update_xaxes(title="Probabilité de malignité prédite", range=[0, 1], tickformat=".0%")
    hist.update_yaxes(title="Patientes")
    mise_en_page(hist, 280)
    hist.update_layout(title=dict(text="Probabilités prédites par classe réelle", font=dict(size=14)),
                       margin=dict(t=70))
    st.plotly_chart(hist, width="stretch", config={"displayModeBar": False})


# ── 3. Prédictions par lot ──────────────────────────────────────────────────
def normaliser(nom: str) -> str:
    """Accepte 'worst radius', 'radius_worst', 'Worst Radius', 'concave points_mean'…"""
    n = re.sub(r"[_\s]+", " ", str(nom).strip().lower())
    m = re.fullmatch(r"(.+) (mean|worst|se)", n)
    if m:
        n = f"{m.group(2)} {m.group(1)}"
    return n


def lire_csv(fichier) -> pd.DataFrame:
    brut = fichier.getvalue()
    df = pd.read_csv(io.BytesIO(brut), sep=None, engine="python")
    df = df.rename(columns={c: normaliser(c) for c in df.columns if normaliser(c) in VARS})
    for v in VARS:
        if v in df and not pd.api.types.is_numeric_dtype(df[v]):  # décimales à la française
            df[v] = pd.to_numeric(df[v].astype(str).str.replace(",", "."), errors="coerce")
    return df


def verite_terrain(df: pd.DataFrame):
    for col in df.columns:
        if col.lower() in ("diagnosis", "diagnostic"):
            s = df[col].astype(str).str.strip().str.upper().str[0]
            return s.map({"M": 1, "B": 0})
        if col.lower() in ("target", "cible"):
            return pd.to_numeric(df[col], errors="coerce").map({0: 1, 1: 0})  # sklearn : 0 = Malin
    return None


with onglet_lot:
    st.markdown("Chargez un fichier CSV avec une ligne par tumeur. Colonnes requises : "
                + ", ".join(f"`{v}`" for v in VARS)
                + ". Le format Kaggle (`radius_worst`, `concave points_mean`…) et le séparateur `;` "
                  "sont aussi acceptés. Une colonne `diagnosis` (M/B) ou `target` (0 = malin) "
                  "permet d'évaluer le modèle sur vos données.")
    modele_csv = paquet["X_test"].head(5).copy()
    modele_csv.insert(0, "id", [f"patiente_{i + 1}" for i in range(5)])
    st.download_button("Télécharger un modèle de CSV", modele_csv.to_csv(index=False).encode("utf-8"),
                       "modele_saisie.csv", "text/csv")
    fichier = st.file_uploader("Fichier CSV", type=["csv", "txt"])

    if fichier is not None:
        try:
            df = lire_csv(fichier)
        except Exception as e:
            st.error(f"Lecture impossible : {e}")
            st.stop()
        manquantes = [v for v in VARS if v not in df.columns]
        if manquantes:
            st.error("Colonnes manquantes : " + ", ".join(manquantes))
            st.stop()
        valides = df[VARS].notna().all(axis=1)
        if (~valides).any():
            st.warning(f"{int((~valides).sum())} ligne(s) avec des valeurs manquantes ou non numériques "
                       "sont ignorées.")
        res = df.copy()
        res["P(Malin)"] = np.nan
        res.loc[valides, "P(Malin)"] = proba_malin(df.loc[valides])
        res["Décision"] = np.where(res["P(Malin)"].isna(), "—",
                                   np.where(res["P(Malin)"] >= seuil, "Suspicion de malignité",
                                            "Probablement bénin"))

        premieres = [c for c in ("id", "P(Malin)", "Décision") if c in res.columns]
        res = res[premieres + [c for c in res.columns if c not in premieres]]
        n_alerte = int((res["Décision"] == "Suspicion de malignité").sum())
        a, b, cc = st.columns(3)
        a.metric("Tumeurs analysées", int(valides.sum()))
        b.metric("Suspicions de malignité", n_alerte)
        cc.metric("Probablement bénignes", int(valides.sum()) - n_alerte)

        y_vrai = verite_terrain(df)
        if y_vrai is not None and y_vrai[valides].notna().any():
            ok = valides & y_vrai.notna()
            cv_ = compter(y_vrai[ok].to_numpy().astype(int), res.loc[ok, "P(Malin)"].to_numpy(), seuil)
            col_mc, col_txt = st.columns([1, 1.4], gap="large")
            col_mc.plotly_chart(matrice_confusion(cv_, f"Performance sur votre fichier — seuil {seuil:.3f}"),
                                width="stretch", config={"displayModeBar": False})
            col_txt.markdown(f"**Diagnostic connu pour {int(ok.sum())} tumeurs.**  \n"
                             f"Rappel Maligne : **{cv_['rappel']:.1%}** · "
                             f"Précision Maligne : **{cv_['precision']:.1%}** · "
                             f"Exactitude : **{cv_['exactitude']:.1%}**")

        def couleur_decision(val):
            if val == "Suspicion de malignité":
                return f"background-color: {FOND_ROSE}; color: {ROSE}; font-weight: 600"
            if val == "Probablement bénin":
                return f"background-color: #EEF4FA; color: {BLEU}; font-weight: 600"
            return ""

        st.dataframe(res.style.map(couleur_decision, subset=["Décision"])
                     .format({"P(Malin)": "{:.1%}"}, na_rep="—"),
                     width="stretch", hide_index=True)
        st.download_button("Télécharger les résultats (CSV)",
                           res.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv",
                           type="primary")

        lignes_ok = res.index[valides].tolist()
        if lignes_ok:
            st.markdown("#### Expliquer une ligne")
            ident = "id" if "id" in res.columns else None
            choix = st.selectbox("Ligne", lignes_ok,
                                 format_func=lambda i: f"{res.loc[i, ident]}" if ident else f"Ligne {i + 1}")
            cas_l = df.loc[[choix], VARS].reset_index(drop=True)
            sv_l = explicateur(paquet)(cas_l)
            st.plotly_chart(graphe_shap(sv_l.values[0], cas_l.iloc[0], float(sv_l.base_values[0]),
                                        float(res.loc[choix, "P(Malin)"])),
                            width="stretch", config={"displayModeBar": False})


# ── 4. Le modèle ────────────────────────────────────────────────────────────
with onglet_modele:
    ct = compter(paquet["y_test_malin"], paquet["proba_test"], SEUIL_REF)
    st.markdown(f"""
**Régression logistique** normalisée (`StandardScaler` → `LogisticRegression(C=1, class_weight='balanced')`),
retenue dans le notebook pour son meilleur rappel Maligne en validation croisée.

- **Variables** (sélection LASSO) : {", ".join(LIBELLES[v] for v in VARS)}.
- **Seuil recommandé** : P(Malin) ≥ {SEUIL_REF:.3f}, choisi en validation croisée sur le train
  (meilleure précision parmi les seuils qui donnent un rappel Maligne ≥ {paquet['rappel_cible']:.2f}).
- **Sur le jeu de test** ({paquet['infos']['n_test']} patientes) au seuil recommandé :
  {ct['fn']} cancer manqué, {ct['fp']} fausses alertes, rappel {ct['rappel']:.1%}, précision {ct['precision']:.1%}.

Le modèle est sauvegardé dans `models/modele_cancer.joblib`. Pour le réentraîner : `python modele.py`.
""")
    st.markdown("#### Effet global des variables (SHAP, jeu de test)")
    st.image(str(Path(__file__).parent / "figures" / "shap_summary.png"), width="stretch")
    st.info("Projet pédagogique : ce modèle n'est pas un outil de diagnostic médical.")
