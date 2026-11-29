"""Streamlit dashboard: browse every result produced by the pipeline.

    python nids.py dashboard            (or: streamlit run dashboard/app.py)

Read-only: it never recomputes anything, it only displays files from <results_dir> and
<processed_dir>. Run the pipeline first (python nids.py pipeline | smoke).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.common.config import load_config

st.set_page_config(page_title="Adaptive NIDS - résultats", page_icon="🛡️", layout="wide")

CONFIGS = {
    "Données réelles (configs/config.yaml)": "configs/config.yaml",
    "Données synthétiques - test du code (configs/synthetic.yaml)": "configs/synthetic.yaml",
}


# ----------------------------------------------------------------------------- loading helpers
@st.cache_data(show_spinner=False)
def _cfg(path: str) -> dict:
    return load_config(path)


@st.cache_data(show_spinner=False)
def _csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def _json(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def has_results(cfg: dict) -> bool:
    return (Path(cfg["paths"]["results_dir"]) / "metrics").exists() and any((Path(cfg["paths"]["results_dir"]) / "metrics").glob("*.csv"))


def csv(cfg: dict, sub: str, name: str) -> pd.DataFrame | None:
    p = Path(cfg["paths"]["results_dir"]) / sub / name
    return _csv(str(p), p.stat().st_mtime) if p.exists() else None


def manifest(cfg: dict, name: str, processed: bool = False) -> dict | None:
    p = Path(cfg["paths"]["processed_dir"]) / name if processed else Path(cfg["paths"]["results_dir"]) / "manifests" / name
    return _json(str(p), p.stat().st_mtime) if p.exists() else None


def fig_path(cfg: dict, name: str) -> Path | None:
    p = Path(cfg["paths"]["results_dir"]) / "figures" / name
    return p if p.exists() else None


def need(stage: str, what: str = "") -> None:
    st.info(f"Pas encore de résultats{(' pour ' + what) if what else ''}. Lancez l'étape `{stage}` : `python nids.py stage {stage}`.")


def show_fig(cfg: dict, name: str, caption: str | None = None) -> None:
    p = fig_path(cfg, name)
    if p:
        st.image(str(p), caption=caption)


def grouped_bars(df: pd.DataFrame, index: str, cols: list[str], title: str = "", ylim=(0, 1)) -> None:
    """Side-by-side bars (st.bar_chart stacks, which is wrong for precision/recall/F1)."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(df))
    w = 0.8 / len(cols)
    for i, c in enumerate(cols):
        ax.bar(x + i * w - 0.4 + w / 2, df[c].to_numpy(), w, label=c)
    ax.set_xticks(x)
    ax.set_xticklabels(df[index].tolist(), rotation=20, ha="right", fontsize=8)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def pct(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    d = df.copy()
    for c in cols:
        if c in d:
            d[c] = (d[c] * 100).round(2)
    return d


# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("🛡️ Adaptive NIDS")
default_idx = 0
labels = list(CONFIGS)
cfgs = {k: _cfg(v) for k, v in CONFIGS.items()}
if not has_results(cfgs[labels[0]]) and has_results(cfgs[labels[1]]):
    default_idx = 1
env_cfg = os.environ.get("NIDS_CONFIG")
if env_cfg:
    for i, v in enumerate(CONFIGS.values()):
        if Path(env_cfg).name == Path(v).name:
            default_idx = i
choice = st.sidebar.selectbox("Jeu de résultats", labels, index=default_idx)
cfg = cfgs[choice]
is_synth = "synthetic" in CONFIGS[choice]

PAGES = ["Vue d'ensemble", "Données et prétraitement", "Détection k-NN / LOF", "Clustering",
         "Règles d'association", "Dérive", "Statique vs adaptatif", "Galerie de figures", "Fichiers"]
page = st.sidebar.radio("Page", PAGES)
st.sidebar.caption(f"Résultats : `{Path(cfg['paths']['results_dir']).relative_to(ROOT) if Path(cfg['paths']['results_dir']).is_relative_to(ROOT) else cfg['paths']['results_dir']}`")
if st.sidebar.button("Recharger les fichiers"):
    st.cache_data.clear()
    st.rerun()

if is_synth:
    st.warning("**Données synthétiques.** Ces chiffres servent uniquement à tester le code. Ne les citez pas dans le rapport.")

if not has_results(cfg) and page not in ("Fichiers",):
    st.title("Aucun résultat trouvé")
    st.write("Lancez d'abord le pipeline :")
    st.code("python nids.py check      # vérifie l'environnement et data/raw\npython nids.py pipeline   # données réelles\npython nids.py smoke      # test rapide sur données synthétiques", language="powershell")
    st.stop()

# ----------------------------------------------------------------------------- pages
if page == "Vue d'ensemble":
    st.title("Vue d'ensemble")
    st.caption("Détection d'intrusions sous dérive : un détecteur ajusté sur le lundi se dégrade-t-il, et une mise à jour guidée par la dérive aide-t-elle ?")
    stages = {
        "Prétraitement": Path(cfg["paths"]["processed_dir"]) / "manifest.json",
        "k-NN / LOF": Path(cfg["paths"]["results_dir"]) / "manifests" / "anomaly_detection.json",
        "Clustering": Path(cfg["paths"]["results_dir"]) / "manifests" / "clustering.json",
        "Règles d'association": Path(cfg["paths"]["results_dir"]) / "manifests" / "association_rules.json",
        "Dérive et adaptatif": Path(cfg["paths"]["results_dir"]) / "manifests" / "drift_adaptive.json",
    }
    cols = st.columns(len(stages))
    for c, (name, p) in zip(cols, stages.items()):
        c.metric(name, "terminé" if p.exists() else "à lancer")

    det = csv(cfg, "metrics", "anomaly_detection_metrics.csv")
    sva = csv(cfg, "metrics", "static_vs_adaptive_overall.csv")
    st.subheader("Chiffres clés (fenêtres tardives, mesurés avec les labels après coup)")
    a, b = st.columns(2)
    with a:
        if det is not None:
            t = det[det["scope_type"] == "overall_later_windows"].sort_values("f1", ascending=False)
            best = t.iloc[0]
            st.metric("Meilleur détecteur (F1)", best["method"])
            st.caption(f"F1 {best['f1']:.3f} · rappel {best['recall']:.3f} · précision {best['precision']:.3f} · fausses alertes {best['fpr']:.3%} · PR-AUC {best['pr_auc']:.3f}")
        else:
            need("anomaly", "k-NN/LOF")
    with b:
        if sva is not None:
            best = sva.sort_values("f1", ascending=False).iloc[0]
            st.metric("Meilleure variante (F1)", best["variant"])
            spread = sva["f1"].max() - sva["f1"].min()
            st.caption(f"F1 {best['f1']:.3f} · écart de F1 entre variantes : {spread:.3f}. " + ("Écart faible : ne pas conclure à un gain." if spread < 0.03 else "Vérifier fenêtre par fenêtre."))
        else:
            need("drift", "statique vs adaptatif")
    summ = Path(cfg["paths"]["results_dir"]) / "summary.md"
    if summ.exists():
        with st.expander("Résumé automatique (summary.md)"):
            st.markdown(summ.read_text(encoding="utf-8"))

elif page == "Données et prétraitement":
    st.title("Données et prétraitement")
    man = manifest(cfg, "manifest.json", processed=True)
    if not man:
        need("preprocess")
        st.stop()
    q = man["quality_pre_cleaning"]
    c = st.columns(4)
    c[0].metric("Flux chargés", f"{man['rows_loaded']:,}")
    c[1].metric("Flux conservés", f"{man['rows_final']:,}")
    c[2].metric("Features", f"{man['n_features']} / {man['n_candidate_columns']}")
    c[3].metric("Part d'attaques", f"{q['attack_share']:.2%}")
    t1, t2, t3, t4 = st.tabs(["Fichiers et qualité", "Nettoyage", "Fenêtres", "Labels"])
    with t1:
        st.dataframe(pd.DataFrame(man["inventory"])[["file", "rows", "columns", "inf_values", "n_labels"]], hide_index=True)
        st.write(f"Doublons exacts : **{q['exact_duplicate_rows']:,}** ({q['duplicate_share']:.2%}) · colonnes constantes : **{len(q['constant_columns'])}** · "
                 f"colonnes avec valeurs infinies : **{len(q['infinite_by_column'])}** · avec valeurs manquantes : **{len(q['missing_by_column'])}**")
    with t2:
        st.dataframe(pd.DataFrame(man["steps"]), hide_index=True)
        st.markdown("**Colonnes écartées et raison**")
        st.dataframe(pd.DataFrame([{"colonne": k, "raison": v} for k, v in man["dropped_features"].items()]), hide_index=True)
        with st.expander("Features conservées"):
            st.write(", ".join(man["features"]))
    with t3:
        w = pd.DataFrame(man["windows"])
        st.write(f"Fenêtres de référence (lundi) : `{man['reference_window_ids']}`")
        st.dataframe(w[["window_id", "window_name", "n_flows", "start", "end"]], hide_index=True)
        st.bar_chart(w.set_index("window_id")["n_flows"])
    with t4:
        lab = pd.Series(man["label_counts_final"], name="flux").sort_values(ascending=False)
        st.bar_chart(np.log10(lab.clip(lower=1)).rename("log10(flux)"))
        st.dataframe(lab.to_frame())
        st.caption("Échelle logarithmique : les classes sont très déséquilibrées. Les labels ne servent qu'à l'évaluation.")

elif page == "Détection k-NN / LOF":
    st.title("Détection k-NN et LOF")
    met = csv(cfg, "metrics", "anomaly_detection_metrics.csv")
    if met is None:
        need("anomaly")
        st.stop()
    tabs = st.tabs(["Résultats", "Par fenêtre", "Par famille d'attaque", "Choix de k", "Coût"])
    with tabs[0]:
        t = met[met["scope_type"] == "overall_later_windows"]
        cols = ["method", "n_attack", "precision", "recall", "f1", "fpr", "pr_auc", "roc_auc"]
        st.dataframe(t[cols].round(3), hide_index=True)
        grouped_bars(t, "method", ["precision", "recall", "f1"], "Précision, rappel et F1 par méthode (fenêtres tardives)")
        h = met[met["scope_type"] == "reference_holdout"][["method", "n", "fpr"]]
        st.markdown("**Contrôle de calibration** : taux de fausses alertes sur des données de référence mises de côté (cible = 1 % pour un seuil au 99e percentile).")
        st.dataframe(h.assign(fpr=(h["fpr"] * 100).round(2)).rename(columns={"fpr": "fausses alertes (%)"}), hide_index=True)
    with tabs[1]:
        w = met[met["scope_type"] == "window"].copy()
        w["fenêtre"] = w["scope"].astype(int)
        m = st.selectbox("Métrique", ["recall", "precision", "f1", "fpr", "pr_auc"], index=0)
        st.line_chart(w.pivot_table(index="fenêtre", columns="method", values=m))
        st.caption("Un détecteur statique perd-il en qualité au fil des fenêtres ? Observez la tendance, pas seulement la moyenne.")
    with tabs[2]:
        fam = csv(cfg, "metrics", "anomaly_detection_family_recall.csv")
        if fam is not None:
            pv = fam.pivot_table(index="label_family", columns="method", values="recall").round(3)
            st.dataframe(pv.style.background_gradient(cmap="RdYlGn", vmin=0, vmax=1))
            st.caption("Les attaques lentes ou discrètes ressemblent souvent à du trafic normal : un faible rappel y est attendu et doit être expliqué.")
    with tabs[3]:
        g = csv(cfg, "metrics", "knn_lof_grid.csv")
        if g is not None:
            st.dataframe(g[["detector", "metric", "k", "spearman_with_next_k", "p99_over_p50", "fit_seconds", "selected"]].round(4), hide_index=True)
            st.caption("k est choisi sans labels : plus petit k dont le classement des scores est stable (corrélation de Spearman avec le k suivant).")
    with tabs[4]:
        rt = csv(cfg, "metrics", "anomaly_detection_runtime.csv")
        if rt is not None:
            st.dataframe(rt.round(3), hide_index=True)

elif page == "Clustering":
    st.title("Clustering : DBSCAN et AGNES")
    man = manifest(cfg, "clustering.json")
    if not man:
        need("clustering")
        st.stop()
    p = man["params"]
    c = st.columns(4)
    c[0].metric("eps (DBSCAN)", f"{p['dbscan']['eps']:.3f}")
    c[1].metric("min_samples", p["dbscan"]["min_samples"])
    c[2].metric("Clusters DBSCAN", p["dbscan"]["n_clusters"])
    c[3].metric("Bruit DBSCAN", f"{p['dbscan']['noise_share']:.1%}")
    tabs = st.tabs(["DBSCAN", "AGNES", "Profils des clusters", "Comparaison avec les labels"])
    with tabs[0]:
        a, b = st.columns(2)
        with a:
            show_fig(cfg, "dbscan_kdistance.png", "Courbe k-distance : eps = coude")
        with b:
            s = csv(cfg, "metrics", "dbscan_sensitivity.csv")
            if s is not None:
                m = st.selectbox("Sensibilité", ["n_clusters", "noise_share", "largest_cluster_share"])
                st.dataframe(s.pivot_table(index="min_samples", columns="eps", values=m).round(3))
                st.caption("Une solution crédible est stable autour du paramètre choisi.")
        st.write("Features utilisées :", ", ".join(p["features"]))
    with tabs[1]:
        t = csv(cfg, "metrics", "agnes_linkage_comparison.csv")
        st.write(f"Choix : linkage **{p['agnes']['linkage']}**, k = **{p['agnes']['k']}**, silhouette {p['agnes']['silhouette']:.3f} (échantillon de {p['agnes']['n_sample']} flux)")
        if t is not None:
            st.line_chart(t.pivot_table(index="k", columns="linkage", values="silhouette"))
            st.dataframe(t.groupby("linkage").agg(cophenetique=("cophenetic_corr", "first"), meilleure_silhouette=("silhouette", "max"),
                                                  plus_gros_cluster_max=("largest_cluster_share", "max")).round(3))
        show_fig(cfg, "agnes_dendrogram.png")
    with tabs[2]:
        pr = csv(cfg, "tables", "cluster_profiles.csv")
        if pr is not None:
            algo = st.radio("Algorithme", sorted(pr["algorithm"].unique()), horizontal=True)
            st.dataframe(pr[pr["algorithm"] == algo][["cluster_id", "size", "share", "share_in_early", "share_in_middle", "share_in_later", "top_features"]].round(3),
                         hide_index=True)
            st.caption("Chaque cluster est décrit par les features qui s'écartent le plus de la moyenne (z-score), sans utiliser de labels.")
    with tabs[3]:
        s = csv(cfg, "metrics", "cluster_posthoc_summary.csv")
        if s is not None:
            st.dataframe(s.round(3), hide_index=True)
            st.caption("Calculé après coup avec les labels. Un NMI/ARI faible est normal : les clusters décrivent un comportement, pas une intention.")

elif page == "Règles d'association":
    st.title("Règles d'association")
    r = csv(cfg, "tables", "association_rules.csv")
    if r is None:
        need("rules")
        st.stop()
    if r.empty:
        st.warning("Aucune règle ne passe les filtres. Baissez `min_support` ou `min_lift` dans configs/config.yaml.")
        st.stop()
    a, b, c = st.columns(3)
    min_lift = a.slider("Lift minimum", 1.0, float(max(2.0, r["lift"].max())), 1.2, 0.05)
    min_conf = b.slider("Confiance minimum", 0.5, 1.0, 0.7, 0.01)
    min_sup = c.slider("Support minimum", 0.0, float(r["support"].max()), 0.0, 0.01)
    f = r[(r["lift"] >= min_lift) & (r["confidence"] >= min_conf) & (r["support"] >= min_sup)]
    st.write(f"**{len(f)}** règles sur {len(r)}")
    cols = [x for x in ["antecedent", "consequent", "support", "confidence", "lift", "growth_rate"] if x in f]
    st.dataframe(f[cols].round(3), hide_index=True)
    if len(f):
        st.scatter_chart(f, x="support", y="confidence", size="lift", color="lift")
    post = csv(cfg, "tables", "association_rules_posthoc.csv")
    if post is not None:
        with st.expander("Après coup : part d'attaques parmi les flux qui vérifient chaque règle"):
            st.dataframe(post.round(3), hide_index=True)
    st.caption("`growth_rate` > 1 : la combinaison est sur-représentée parmi les flux signalés par le détecteur. Une règle décrit une co-occurrence, pas une cause.")

elif page == "Dérive":
    st.title("Détection de dérive")
    s = csv(cfg, "metrics", "drift_window_summary.csv")
    if s is None:
        need("drift")
        st.stop()
    d = cfg["drift"]
    st.write(f"Seuils : PSI avertissement {d['psi_warn']}, majeur {d['psi_major']} · fenêtre en dérive si ≥ {d['trigger_feature_share']:.0%} des features sont majeures · confirmation après {d['persistence']} fenêtres consécutives.")
    st.dataframe(s[["window_id", "window_name", "n", "mean_psi", "max_psi", "share_psi_major", "share_ks_material", "mean_js", "status", "confirmed_drift", "top_features"]].round(3),
                 hide_index=True)
    a, b = st.columns(2)
    with a:
        st.markdown("**Part de features en dérive majeure, par fenêtre**")
        st.bar_chart(s.set_index("window_id")["share_psi_major"])
    with b:
        dva = csv(cfg, "metrics", "drift_vs_attack_share.csv")
        if dva is not None:
            st.markdown("**Dérive contre part réelle d'attaques** (labels, après coup)")
            st.line_chart(dva.set_index("window_id")[["share_psi_major", "attack_share"]])
    st.info("Une alarme de dérive sur les features n'est pas une alarme d'attaque : les rafales d'attaques déplacent aussi les distributions. La dérive du concept n'est pas observable sans labels.")
    f = csv(cfg, "tables", "drift_feature_indicators.csv")
    if f is not None:
        w = st.selectbox("Détail des features pour la fenêtre", sorted(f["window_id"].unique()))
        st.dataframe(f[f["window_id"] == w].sort_values("psi", ascending=False)[["feature", "psi", "ks_stat", "js_divergence"]].round(3), hide_index=True)
    show_fig(cfg, "drift_psi_heatmap.png")

elif page == "Statique vs adaptatif":
    st.title("Pipeline statique vs adaptatif")
    ov = csv(cfg, "metrics", "static_vs_adaptive_overall.csv")
    if ov is None:
        need("drift")
        st.stop()
    st.markdown("`static` : jamais mis à jour · `adaptive_drift` : mis à jour seulement sur dérive confirmée · `adaptive_periodic` : mis à jour à chaque fenêtre (référence naïve). Chaque fenêtre est évaluée avec le modèle disponible **avant** elle.")
    st.dataframe(ov[["variant", "n", "n_attack", "recall", "precision", "f1", "fpr", "pr_auc"]].round(3), hide_index=True)
    spread = ov["f1"].max() - ov["f1"].min()
    if spread < 0.03:
        st.warning(f"Écart de F1 entre variantes : {spread:.3f}. C'est faible : une seule semaine de données ne permet pas de conclure à un gain.")
    tabs = st.tabs(["Par fenêtre", "Par groupe de fenêtres", "Journal des mises à jour", "Par famille d'attaque"])
    with tabs[0]:
        w = csv(cfg, "metrics", "static_vs_adaptive_windows.csv")
        if w is not None:
            m = st.selectbox("Métrique", ["f1", "recall", "precision", "fpr", "pr_auc"])
            st.line_chart(w.pivot_table(index="window_id", columns="variant", values=m))
    with tabs[1]:
        cs = csv(cfg, "metrics", "static_vs_adaptive_coarse.csv")
        if cs is not None:
            st.dataframe(cs[["variant", "window_name", "recall", "precision", "f1", "fpr", "pr_auc"]].round(3), hide_index=True)
    with tabs[2]:
        lg = csv(cfg, "tables", "adaptive_update_log.csv")
        if lg is not None:
            v = st.selectbox("Variante", sorted(lg["variant"].unique()), index=sorted(lg["variant"].unique()).index("adaptive_drift") if "adaptive_drift" in set(lg["variant"]) else 0)
            g = lg[lg["variant"] == v]
            st.dataframe(g[["window_id", "flag_rate", "threshold", "status", "confirmed_drift", "buffer_size", "action", "reason"]].round(3), hide_index=True)
            st.line_chart(g.set_index("window_id")[["threshold"]])
            ev = lg[lg["action"].isin(["update", "reject", "rollback", "hold"])]
            st.caption(f"{int((lg['action'] == 'update').sum())} mises à jour, {int((lg['action'] == 'reject').sum())} refusées, {int((lg['action'] == 'rollback').sum())} annulées, {int((lg['action'] == 'hold').sum())} bloquées (toutes variantes). À mentionner dans le rapport.")
    with tabs[3]:
        fm = csv(cfg, "metrics", "static_vs_adaptive_family_recall.csv")
        if fm is not None:
            pv = fm.pivot_table(index="label_family", columns="variant", values="recall").round(3)
            st.dataframe(pv.style.background_gradient(cmap="RdYlGn", vmin=0, vmax=1))
            st.caption("Vérifier qu'une adaptation n'a pas fait baisser le rappel d'une famille d'attaque : signe possible d'empoisonnement.")
    show_fig(cfg, "adaptive_pr_curves.png")

elif page == "Galerie de figures":
    st.title("Galerie de figures")
    figs = sorted((Path(cfg["paths"]["results_dir"]) / "figures").glob("*.png"))
    if not figs:
        st.info("Aucune figure. Lancez le pipeline.")
    cols = st.columns(2)
    for i, p in enumerate(figs):
        cols[i % 2].image(str(p), caption=p.name)

else:
    st.title("Fichiers")
    base = Path(cfg["paths"]["results_dir"])
    for sub in ["metrics", "tables", "manifests", "figures"]:
        files = sorted((base / sub).glob("*")) if (base / sub).exists() else []
        if files:
            with st.expander(f"{sub}/ ({len(files)})", expanded=sub == "metrics"):
                for p in files:
                    c1, c2 = st.columns([4, 1])
                    c1.write(f"`{p.name}` · {p.stat().st_size / 1e3:.0f} Ko")
                    c2.download_button("Télécharger", p.read_bytes(), file_name=p.name, key=f"dl_{sub}_{p.name}")
    for name in ["summary.md"]:
        p = base / name
        if p.exists():
            st.download_button("Télécharger summary.md", p.read_bytes(), file_name=name)
