"""
Customer Segmentation with RFM and K-Means
==========================================

Author: Jatin Bansal

What this script does
---------------------
1. Loads the UCI "Online Retail II" dataset (about 1 million transactions).
2. Cleans it (removes cancellations, returns, missing customers, bad prices).
3. Builds one row per customer with three RFM features:
      Recency   - days since the customer's last purchase
      Frequency - number of different invoices (orders)
      Monetary  - total money spent
4. Scales the features and tests K-Means for k = 2..10
   (elbow method + silhouette score).
5. Groups customers into segments (default k = 4).
6. Names each segment, suggests a sales action for it and saves
   charts, CSV files and a short summary report.

How to run
----------
    python src/segmentation.py                # uses k = 4
    python src/segmentation.py --k 5          # try another number of segments
    python src/segmentation.py --data path/to/file.xlsx
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "online_retail_II.xlsx"
CACHE_FILE = ROOT / "data" / "processed" / "transactions_clean.csv"
OUT_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"
REPORT_FILE = ROOT / "reports" / "summary.md"
STEPS_FILE = ROOT / "data" / "processed" / "cleaning_steps.csv"

RANDOM_STATE = 42

# The two sheets in the Excel file use these names. Older copies of the data
# use slightly different column names, so we map them to one standard.
COLUMN_MAP = {
    "Invoice": "invoice", "InvoiceNo": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "price", "UnitPrice": "price",
    "Customer ID": "customer_id", "CustomerID": "customer_id",
    "Country": "country",
}

# Suggested business action for each named segment
ACTIONS = {
    "Champions": "Reward them: early access to new products, loyalty perks, ask for reviews and referrals.",
    "New / Promising": "Turn them into regulars: welcome series, second-order discount and product recommendations.",
    "At Risk (High Value)": "Win them back first: personal outreach and a strong, time-limited offer - they used to spend a lot.",
    "Lost / Hibernating": "Low-cost reactivation email only; if there is no response, stop spending marketing budget on them.",
}


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    """Read the raw Excel file (both sheets) or a CSV file."""
    if CACHE_FILE.exists() and path == RAW_FILE:
        print(f"Loading cleaned cache: {CACHE_FILE.name}")
        return pd.read_csv(CACHE_FILE, parse_dates=["invoice_date"], dtype={"invoice": str, "stock_code": str})

    print(f"Reading {path.name} (the Excel file takes 1-3 minutes the first time)...")
    if path.suffix.lower() in (".xlsx", ".xls"):
        sheets = pd.read_excel(path, sheet_name=None)  # all sheets
        df = pd.concat(sheets.values(), ignore_index=True)
    else:
        df = pd.read_csv(path, encoding="latin-1")

    df = df.rename(columns=COLUMN_MAP)
    missing = {"invoice", "quantity", "invoice_date", "price", "customer_id"} - set(df.columns)
    if missing:
        raise ValueError(f"These columns are missing from the data: {missing}")
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    return df


# ---------------------------------------------------------------------------
# 2. Clean
# ---------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only real, completed sales from known customers."""
    steps = [("raw rows", len(df))]

    df = df.dropna(subset=["customer_id"]).copy()
    steps.append(("after removing rows without customer ID", len(df)))

    df["invoice"] = df["invoice"].astype(str)
    df = df[~df["invoice"].str.startswith("C")]  # 'C' = cancelled invoice
    steps.append(("after removing cancellations", len(df)))

    df = df[(df["quantity"] > 0) & (df["price"] > 0)]
    steps.append(("after removing returns and zero prices", len(df)))

    df = df.drop_duplicates()
    steps.append(("after removing duplicates", len(df)))

    df["customer_id"] = df["customer_id"].astype(int)
    df["revenue"] = df["quantity"] * df["price"]

    for label, n in steps:
        print(f"  {label:<45} {n:>10,}")
    df.attrs["cleaning_steps"] = steps
    return df


# ---------------------------------------------------------------------------
# 3. RFM features
# ---------------------------------------------------------------------------
def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """One row per customer: Recency, Frequency, Monetary."""
    snapshot = df["invoice_date"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("customer_id").agg(
        recency=("invoice_date", lambda d: (snapshot - d.max()).days),
        frequency=("invoice", "nunique"),
        monetary=("revenue", "sum"),
    )
    # Remove extreme outliers (top 1% spenders / orderers are usually
    # wholesalers and would form their own tiny cluster).
    upper_m = rfm["monetary"].quantile(0.99)
    upper_f = rfm["frequency"].quantile(0.99)
    outliers = (rfm["monetary"] > upper_m) | (rfm["frequency"] > upper_f)
    rfm.attrs["outliers_removed"] = int(outliers.sum())
    return rfm[~outliers]


# ---------------------------------------------------------------------------
# 4. Choose k
# ---------------------------------------------------------------------------
def scale(rfm: pd.DataFrame) -> np.ndarray:
    """Log-transform (the data is very skewed) and standardise."""
    logged = np.log1p(rfm[["recency", "frequency", "monetary"]])
    return StandardScaler().fit_transform(logged)


def evaluate_k(X: np.ndarray, k_range=range(2, 11)) -> pd.DataFrame:
    rows = []
    sample = X if len(X) <= 5000 else X[np.random.default_rng(RANDOM_STATE).choice(len(X), 5000, replace=False)]
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        sil = silhouette_score(sample, km.predict(sample))
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
        print(f"  k={k:<3} inertia={km.inertia_:>10.0f}  silhouette={sil:.3f}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Segment + name
# ---------------------------------------------------------------------------
def segment(rfm: pd.DataFrame, X: np.ndarray, k: int) -> pd.DataFrame:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
    rfm = rfm.copy()
    rfm["cluster"] = km.labels_

    prof = rfm.groupby("cluster")[["recency", "frequency", "monetary"]].mean()

    if k == 4:
        # Name the clusters with a simple 2 x 2 logic:
        #   the 2 clusters with the most recent purchases = "recent"
        #   inside each pair, the one that spends more = "high value"
        by_recency = prof.sort_values("recency").index.tolist()
        recent, inactive = by_recency[:2], by_recency[2:]
        recent_hi, recent_lo = sorted(recent, key=lambda c: -prof.loc[c, "monetary"])
        inactive_hi, inactive_lo = sorted(inactive, key=lambda c: -prof.loc[c, "monetary"])
        order = [recent_hi, recent_lo, inactive_hi, inactive_lo]
        names = ["Champions", "New / Promising", "At Risk (High Value)", "Lost / Hibernating"]
    else:
        # Other k: rank by an overall value score (recent, frequent, high spend first)
        score = (-prof["recency"].rank() + prof["frequency"].rank() + prof["monetary"].rank())
        order = score.sort_values(ascending=False).index.tolist()
        names = [f"Segment {i + 1}" for i in range(k)]
    mapping = {cluster: names[i] for i, cluster in enumerate(order)}
    rfm["segment"] = rfm["cluster"].map(mapping)
    rfm.attrs["segment_order"] = names
    return rfm


def profile(rfm: pd.DataFrame) -> pd.DataFrame:
    order = rfm.attrs["segment_order"]
    p = rfm.groupby("segment").agg(
        customers=("recency", "size"),
        avg_recency_days=("recency", "mean"),
        avg_orders=("frequency", "mean"),
        avg_spend=("monetary", "mean"),
        total_revenue=("monetary", "sum"),
    ).reindex(order)
    p["share_of_customers_%"] = 100 * p["customers"] / p["customers"].sum()
    p["share_of_revenue_%"] = 100 * p["total_revenue"] / p["total_revenue"].sum()
    p["recommended_action"] = [ACTIONS.get(s, "Review this group manually.") for s in p.index]
    return p.round(1)


# ---------------------------------------------------------------------------
# 6. Charts
# ---------------------------------------------------------------------------
PALETTE = ["#2B50EC", "#2FB463", "#F5A524", "#E5484D", "#8B5CF6", "#14B8A6", "#64748B", "#EC4899", "#0EA5E9", "#A3A3A3"]


def save_charts(scores: pd.DataFrame, rfm: pd.DataFrame, prof: pd.DataFrame, k: int) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    order = rfm.attrs["segment_order"]
    colors = dict(zip(order, PALETTE))

    # Elbow + silhouette
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(scores["k"], scores["inertia"], marker="o", color="#2B50EC", label="Inertia (elbow)")
    ax1.set_xlabel("Number of segments (k)")
    ax1.set_ylabel("Inertia", color="#2B50EC")
    ax2 = ax1.twinx()
    ax2.plot(scores["k"], scores["silhouette"], marker="s", color="#F5A524", label="Silhouette score")
    ax2.set_ylabel("Silhouette score", color="#F5A524")
    ax1.axvline(k, color="#999999", linestyle="--")
    ax1.set_title("Choosing the number of segments")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_choose_k.png", dpi=150)
    plt.close(fig)

    # Segment sizes vs revenue share
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(prof))
    ax.bar(x - 0.2, prof["share_of_customers_%"], width=0.4, label="% of customers", color="#C7D2FE")
    ax.bar(x + 0.2, prof["share_of_revenue_%"], width=0.4, label="% of revenue", color="#2B50EC")
    ax.set_xticks(x, prof.index)
    ax.set_ylabel("%")
    ax.set_title("Each segment's share of customers vs. share of revenue")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_customers_vs_revenue.png", dpi=150)
    plt.close(fig)

    # RFM distributions per segment
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, col, title in zip(axes, ["recency", "frequency", "monetary"],
                              ["Recency (days, lower = better)", "Frequency (orders)", "Monetary (total spend)"]):
        sns.boxplot(data=rfm, x="segment", y=col, order=order, hue="segment", palette=colors,
                    legend=False, ax=ax, showfliers=False)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("How the segments differ")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_rfm_by_segment.png", dpi=150)
    plt.close(fig)

    # Scatter: recency vs spend
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=rfm, x="recency", y="monetary", hue="segment", hue_order=order,
                    palette=colors, s=14, alpha=0.6, ax=ax)
    ax.set_yscale("log")
    ax.set_xlabel("Days since last purchase")
    ax.set_ylabel("Total spend (log scale)")
    ax.set_title("Customers by recency and spend")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_recency_vs_spend.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Report
# ---------------------------------------------------------------------------
def write_report(df: pd.DataFrame, rfm: pd.DataFrame, prof: pd.DataFrame, scores: pd.DataFrame, k: int) -> None:
    best_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
    lines = [
        "# Customer Segmentation - Results",
        "",
        f"- Transactions analysed after cleaning: **{len(df):,}**",
        f"- Customers segmented: **{len(rfm):,}** ({rfm.attrs.get('outliers_removed', 0)} extreme outliers removed)",
        f"- Period: {df['invoice_date'].min():%d %b %Y} to {df['invoice_date'].max():%d %b %Y}",
        f"- Segments used: **k = {k}** (highest silhouette score was at k = {best_k})",
        "",
        "## Segments",
        "",
        "| Segment | Customers | % customers | % revenue | Avg days since last order | Avg orders | Avg spend |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in prof.iterrows():
        lines.append(f"| {name} | {int(r['customers']):,} | {r['share_of_customers_%']}% | {r['share_of_revenue_%']}% | "
                     f"{r['avg_recency_days']} | {r['avg_orders']} | {r['avg_spend']:,.0f} |")
    lines += ["", "## Recommended actions", ""]
    for name, r in prof.iterrows():
        lines.append(f"- **{name}:** {r['recommended_action']}")
    lines += ["", "## Data cleaning", ""]
    steps = df.attrs.get("cleaning_steps")
    if not steps and STEPS_FILE.exists():
        steps = pd.read_csv(STEPS_FILE).itertuples(index=False)
    for label, n in steps or []:
        lines.append(f"- {label}: {int(n):,}")
    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="RFM + K-Means customer segmentation")
    parser.add_argument("--data", type=Path, default=RAW_FILE, help="Path to the Excel or CSV file")
    parser.add_argument("--k", type=int, default=4, help="Number of segments (default 4)")
    args = parser.parse_args()

    if not args.data.exists():
        raise SystemExit(f"Data file not found: {args.data}\nSee README.md, step 'Get the data'.")

    print("\n[1/6] Loading data")
    df = load_data(args.data)

    print("\n[2/6] Cleaning data")
    if "revenue" not in df.columns:
        df = clean_data(df)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(df.attrs["cleaning_steps"], columns=["step", "rows"]).to_csv(STEPS_FILE, index=False)
        if args.data == RAW_FILE:
            df.to_csv(CACHE_FILE, index=False)
            print(f"  saved cleaned data to {CACHE_FILE.relative_to(ROOT)} (faster next time)")
    else:
        print("  already clean (from cache)")

    print("\n[3/6] Building RFM features")
    rfm = build_rfm(df)
    print(f"  customers: {len(rfm):,}  (outliers removed: {rfm.attrs['outliers_removed']})")

    print("\n[4/6] Testing k = 2..10")
    X = scale(rfm)
    scores = evaluate_k(X)

    print(f"\n[5/6] Segmenting with k = {args.k}")
    rfm = segment(rfm, X, args.k)
    prof = profile(rfm)
    print(prof[["customers", "share_of_customers_%", "share_of_revenue_%", "avg_recency_days", "avg_orders", "avg_spend"]].to_string())

    print("\n[6/6] Saving charts and results")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rfm.to_csv(OUT_DIR / "customer_segments.csv")
    prof.to_csv(OUT_DIR / "segment_profile.csv")
    scores.to_csv(OUT_DIR / "k_scores.csv", index=False)
    save_charts(scores, rfm, prof, args.k)
    write_report(df, rfm, prof, scores, args.k)
    print(f"  charts  -> {FIG_DIR.relative_to(ROOT)}/")
    print(f"  report  -> {REPORT_FILE.relative_to(ROOT)}")
    print("\nDone.")


if __name__ == "__main__":
    main()
