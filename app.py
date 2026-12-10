from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import ks_2samp

DATA = Path(__file__).parent / "data"
TARGET = "default.payment.next.month"
CAT_COLS = ["SEX", "EDUCATION", "MARRIAGE", TARGET]

def _version_tuple(v):
    parts = []
    for p in v.split(".")[:2]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


# Newer Streamlit (1.50+) wants width="stretch"; older versions only know
# use_container_width=True. Pick by version so both work.
if _version_tuple(st.__version__) >= (1, 50):
    FULL_DF = {"width": "stretch"}
    FULL_PLOT = {"width": "stretch"}
else:
    FULL_DF = {"use_container_width": True}
    FULL_PLOT = {"use_container_width": True}

REAL_COLOR = "#4C78A8"
SYN_COLOR = "#F2A33A"
TEAL = "#2BB3A3"

st.set_page_config(page_title="Synthetic banking data", page_icon="🏦", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    div[data-testid="stMetric"] {
        background: rgba(128,140,160,0.10);
        border-radius: 12px;
        padding: 14px 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------- data
@st.cache_data
def load_data():
    real = pd.read_csv(DATA / "train.csv")
    ctgan = pd.read_csv(DATA / "synthetic_ctgan_pay_numeric_cond.csv")
    gc = pd.read_csv(DATA / "synthetic_gc_pay_numeric.csv")
    final = pd.read_csv(DATA / "final_comparison.csv").set_index("Data")
    mia = pd.read_csv(DATA / "membership_inference.csv").set_index("Synthetic data")
    return real, ctgan, gc, final, mia


@st.cache_data
def column_stats(choice_key: str):
    """KS (numeric) and TV distance (categorical) for every column."""
    real, ctgan, gc, _, _ = load_data()
    synth = ctgan if choice_key == "ctgan" else gc
    rows = []
    for c in real.columns:
        if c in CAT_COLS:
            p = real[c].value_counts(normalize=True)
            q = synth[c].value_counts(normalize=True)
            idx = p.index.union(q.index)
            tvd = 0.5 * (p.reindex(idx, fill_value=0) - q.reindex(idx, fill_value=0)).abs().sum()
            rows.append({"Column": c, "Type": "categorical", "Metric": "TV distance", "Value": tvd})
        else:
            rows.append({"Column": c, "Type": "numeric", "Metric": "KS statistic",
                         "Value": ks_2samp(real[c], synth[c]).statistic})
    return pd.DataFrame(rows)


@st.cache_data
def correlation_gap(choice_key: str):
    real, ctgan, gc, _, _ = load_data()
    synth = ctgan if choice_key == "ctgan" else gc
    c_real = real.corr()
    c_syn = synth[real.columns].corr()
    diff = (c_real - c_syn).abs()
    upper = diff.where(np.triu(np.ones(diff.shape, dtype=bool), k=1)).stack()
    top = upper.sort_values(ascending=False).head(5).reset_index()
    top.columns = ["Column A", "Column B", "Absolute gap"]
    return c_real, c_syn, diff, top


real, ctgan, gc, final, mia = load_data()

# ----------------------------------------------------------------- sidebar
OPTIONS = {
    "CTGAN (final model)": ("ctgan", "CTGAN + target conditioning", ctgan),
    "Gaussian Copula (baseline)": ("gc", "Gaussian Copula", gc),
}

with st.sidebar:
    st.header("Settings")
    choice = st.radio("Synthetic dataset", list(OPTIONS))
    key, final_name, synth = OPTIONS[choice]
    st.caption(
        "The real data is the 24,000-row training split. "
        "Both synthetic datasets were generated from this split only."
    )
    st.divider()
    st.markdown(
        "**Dataset:** UCI Default of Credit Card Clients (Taiwan)  \n"
        "**Tools:** SDV 2.2.0, sdmetrics, scikit-learn"
    )

# ----------------------------------------------------------------- header
st.title("Privacy-preserving synthetic banking data")
st.write(
    "Can a bank share data that looks and behaves like its real customer data, "
    "without exposing any real customer? This panel compares the real credit card "
    "data with two synthetic versions, using quality, utility and privacy tests."
)

k1, k2, k3, k4 = st.columns(4)
q = final.loc[final_name, "Overall quality"]
auc = final.loc[final_name, "ROC-AUC"]
real_auc = final.loc["Real data (reference)", "ROC-AUC"]
dcr = final.loc[final_name, "Median DCR"]
mia_auc = mia.loc[final_name, "Attack AUC"]
k1.metric("Overall quality (SDV)", f"{q:.3f}", help="Average of Column Shapes and Column Pair Trends. 1.0 = identical.")
k2.metric("Utility: TSTR ROC-AUC", f"{auc:.3f}", f"{auc - real_auc:+.3f} vs real data",
          help="Random Forest trained on synthetic data, tested on real held-out data.")
k3.metric("Median DCR", f"{dcr:.3f}",
          help="DCR on MinMax-scaled columns. Real held-out rows: "
               f"{final.loc['Real data (reference)', 'Median DCR']:.3f}.")
k4.metric("Membership inference AUC", f"{mia_auc:.3f}",
          help="0.5 = the attacker guesses at random.")

tab_over, tab_dist, tab_corr, tab_res, tab_data = st.tabs(
    ["Overview", "Distributions", "Correlations", "Utility and privacy", "Data and download"]
)

# ----------------------------------------------------------------- overview
with tab_over:
    c1, c2, c3 = st.columns(3)
    c1.metric("Real rows", f"{len(real):,}")
    c2.metric("CTGAN rows", f"{len(ctgan):,}")
    c3.metric("Gaussian Copula rows", f"{len(gc):,}")

    st.subheader("How the project works")
    st.markdown(
        """
1. **Data.** UCI Default of Credit Card Clients, split 80/20 (stratified). Only the 24,000-row training part is used for generation.
2. **Generators.** Gaussian Copula (statistical baseline) and CTGAN (GAN for tables, 300 epochs). The final CTGAN uses target conditioning so the default rate matches the real 22.1%.
3. **Quality.** SDV quality report (column shapes, column pair trends), plus KS and TV distance per column.
4. **Utility.** TSTR: train on synthetic, test on real. Compared with train-on-real.
5. **Privacy.** Exact copies, distance to closest record (DCR), and a distance-based membership inference attack.
        """
    )

    st.subheader("Summary of all datasets")
    show_cols = ["Overall quality", "Column Shapes", "Column Pair Trends", "ROC-AUC",
                 "Median DCR", "Exact copies (%)", "Default rate"]
    st.dataframe(final[show_cols].round(4), **FULL_DF)
    st.caption(
        "Real data row = reference: its DCR is the distance of held-out real rows to the training rows, "
        "and ROC-AUC is the train-on-real ceiling."
    )

    st.info(
        "These are empirical checks, not a formal privacy guarantee. "
        "No differential privacy was applied and only one simple attack was tested."
    )

# ----------------------------------------------------------------- distributions
with tab_dist:
    st.subheader(f"Real vs synthetic: {choice}")
    col = st.selectbox("Column", list(real.columns))
    stats = column_stats(key)
    row = stats[stats["Column"] == col].iloc[0]

    left, right = st.columns([3, 1])
    with left:
        fig, ax = plt.subplots(figsize=(8, 3.8))
        if col in CAT_COLS:
            comp = pd.concat(
                [real[col].value_counts(normalize=True).rename("Real"),
                 synth[col].value_counts(normalize=True).rename("Synthetic")],
                axis=1,
            ).fillna(0).sort_index()
            comp.plot.bar(ax=ax, color=[REAL_COLOR, SYN_COLOR], rot=0)
            ax.set_ylabel("Share of rows")
        else:
            lo, hi = np.percentile(real[col], [1, 99])
            bins = np.linspace(lo, hi, 31)
            ax.hist(real[col], bins=bins, alpha=0.6, density=True, label="Real", color=REAL_COLOR)
            ax.hist(synth[col], bins=bins, alpha=0.6, density=True, label="Synthetic", color=SYN_COLOR)
            ax.set_ylabel("Density")
            ax.legend()
            ax.set_xlabel(f"{col} (1st to 99th percentile of real data)")
        ax.set_title(col)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, **FULL_PLOT)
        plt.close(fig)
    with right:
        st.metric(row["Metric"], f"{row['Value']:.3f}", help="0 = identical distributions.")
        if col in CAT_COLS:
            st.caption("Categorical column: total variation distance between category shares.")
        else:
            st.caption("Numeric column: maximum gap between the two cumulative distributions.")

    st.subheader("Where the synthetic data differs most")
    num_stats = stats[stats["Type"] == "numeric"].sort_values("Value", ascending=False).head(8)
    cat_stats = stats[stats["Type"] == "categorical"].sort_values("Value", ascending=False)
    a, b = st.columns(2)
    with a:
        st.caption("Numeric columns, KS statistic (top 8)")
        st.bar_chart(num_stats.set_index("Column")["Value"], color=TEAL)
    with b:
        st.caption("Categorical columns, TV distance")
        st.bar_chart(cat_stats.set_index("Column")["Value"], color=SYN_COLOR)

# ----------------------------------------------------------------- correlations
with tab_corr:
    st.subheader(f"Correlation structure: {choice}")
    c_real, c_syn, diff, top = correlation_gap(key)
    m1, m2 = st.columns(2)
    m1.metric("Mean absolute gap", f"{diff.values.mean():.3f}")
    m2.metric("Largest gap", f"{diff.values.max():.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, mat, title, vmin in zip(
        axes, [c_real, c_syn, diff], ["Real", "Synthetic", "Absolute difference"], [-1, -1, 0]
    ):
        im = ax.imshow(mat, cmap="viridis", vmin=vmin, vmax=1)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    st.pyplot(fig, **FULL_PLOT)
    plt.close(fig)

    st.caption("Column pairs with the biggest correlation gap")
    st.dataframe(top.round(3), **FULL_DF, hide_index=True)

# ----------------------------------------------------------------- utility and privacy
with tab_res:
    st.subheader("Utility: train on synthetic, test on real (TSTR)")
    util = final["ROC-AUC"]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    colors = [REAL_COLOR if "Real" in n else (TEAL if n == final_name else "#9AA5B8") for n in util.index]
    ax.barh(util.index[::-1], util.values[::-1], color=colors[::-1])
    for i, v in enumerate(util.values[::-1]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center")
    ax.set_xlim(0.5, 0.82)
    ax.set_xlabel("ROC-AUC on real held-out data")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, **FULL_PLOT)
    plt.close(fig)
    st.caption(
        "ROC-AUC is the main utility metric because F1 depends on the decision threshold. "
        "The highlighted bar is the dataset selected in the sidebar."
    )

    st.subheader("Privacy: membership inference attack")
    st.write(
        "The attacker scores each real row by its distance to the closest synthetic row. "
        "If the model memorised training rows, members would be closer than non-members. "
        "An AUC near 0.5 means the attacker cannot tell them apart."
    )
    fig, ax = plt.subplots(figsize=(8, 2.8))
    vals = mia["Attack AUC"]
    ax.barh(vals.index[::-1], vals.values[::-1], color=TEAL)
    ax.axvline(0.5, color="#C0392B", linestyle="--", linewidth=1)
    ax.text(0.5, len(vals) - 0.45, " random guess (0.5)", color="#C0392B", va="bottom")
    ax.set_xlim(0.4, 0.7)
    for i, v in enumerate(vals.values[::-1]):
        ax.text(v + 0.004, i, f"{v:.4f}", va="center")
    ax.set_xlabel("Attack AUC")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, **FULL_PLOT)
    plt.close(fig)
    st.dataframe(mia, **FULL_DF)

    st.subheader("Exact copies and distance to closest record")
    priv = final[["Median DCR", "Exact copies (%)"]]
    st.dataframe(priv, **FULL_DF)
    st.caption(
        "Real data row: held-out real rows compared with the training rows (0.12% exact matches are natural duplicates in the data). "
        "DCR is approximate because categorical columns are scaled like numbers. "
        "A larger Gaussian Copula distance partly reflects a poorer fit, not stronger privacy."
    )

# ----------------------------------------------------------------- data
with tab_data:
    st.subheader("Look at the rows")
    n = st.slider("Rows to show", 5, 50, 10)
    a, b = st.columns(2)
    with a:
        st.caption("Real (training split)")
        st.dataframe(real.head(n), **FULL_DF)
    with b:
        st.caption(f"Synthetic: {choice}")
        st.dataframe(synth.head(n), **FULL_DF)

    st.subheader("Class balance")
    bal = pd.DataFrame({
        "Real": real[TARGET].value_counts(normalize=True),
        "Synthetic": synth[TARGET].value_counts(normalize=True),
    }).rename(index={0: "No default (0)", 1: "Default (1)"})
    st.dataframe(bal.round(4), **FULL_DF)

    st.subheader("Download")
    st.download_button(
        f"Download {choice} as CSV",
        synth.to_csv(index=False).encode("utf-8"),
        file_name=f"synthetic_{key}.csv",
        mime="text/csv",
    )