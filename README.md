# Customer Segmentation with RFM and K-Means

Grouping the customers of an online retailer into clear segments, so that sales and marketing can treat each group differently instead of sending the same offer to everyone.

**Tools:** Python · Pandas · scikit-learn (K-Means) · Matplotlib · Seaborn

---

## Business question

> Which groups of customers does the business have, how much revenue does each group bring, and what should sales do with each one?

## Data

- **Source:** [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository (CC BY 4.0)
- **What it contains:** about 1 million transactions of a UK-based online gift retailer, December 2009 to December 2011
- **Columns used:** invoice, quantity, invoice date, price, customer ID

Citation: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D

## Approach

1. **Cleaning:** removed rows without a customer ID, cancelled invoices (starting with "C"), returns, zero prices and duplicates.
2. **RFM features:** one row per customer:
   - **Recency:** days since the last purchase
   - **Frequency:** number of orders
   - **Monetary:** total spend
3. **Preparation:** removed the top 1% extreme spenders (mostly wholesalers), log-transformed and standardised the features.
4. **Choosing k:** tested k = 2 to 10 with the elbow method and the silhouette score.
5. **K-Means with k = 4:** four segments that are easy to explain and act on.
6. **Business translation:** named each segment and wrote a concrete action for sales.

## Results

**5,796 customers** segmented into 4 groups:

| Segment | Customers | % of customers | % of revenue | Last order (avg) | Orders (avg) | Spend (avg) | Recommended action |
|---|---|---|---|---|---|---|---|
| Champions | 1,280 | 22.1% | **65.3%** | 31 days ago | 14.1 | £5,824 | Reward: early access, loyalty perks, referrals |
| New / Promising | 1,194 | 20.6% | 8.2% | 30 days ago | 2.8 | £784 | Welcome series and second-order discount |
| At Risk (High Value) | 1,444 | 24.9% | 21.6% | 244 days ago | 4.7 | £1,709 | Personal win-back with a strong, time-limited offer |
| Lost / Hibernating | 1,878 | 32.4% | 5.0% | 401 days ago | 1.3 | £302 | Low-cost reactivation email only |

**Key insights**

- **Champions are 22% of customers but bring 65% of revenue.** Protecting this group matters more than anything else.
- **One in four customers is high-value but has not ordered for about 8 months.** They made up 22% of revenue, which makes them the biggest win-back opportunity.
- **A third of customers are lost** and bring only 5% of revenue, so marketing budget should not go to expensive campaigns for them.

![Customers vs revenue](reports/figures/02_customers_vs_revenue.png)
![RFM by segment](reports/figures/03_rfm_by_segment.png)
![Choosing k](reports/figures/01_choose_k.png)

## How to run

```bash
# 1. Install the libraries
pip install -r requirements.txt

# 2. Download the data from the UCI link above, unzip it and put
#    online_retail_II.xlsx into the folder data/raw/

# 3. Run
python src/segmentation.py          # 4 segments
python src/segmentation.py --k 5    # try another number
```

The first run reads the Excel file (1-3 minutes) and saves a cleaned copy, so later runs are fast.

## Project structure

```
customer-segmentation/
├── data/
│   ├── raw/                 # the downloaded Excel file (not uploaded to GitHub)
│   └── processed/           # segment results as CSV
├── reports/
│   ├── figures/             # charts
│   └── summary.md           # results report, created by the script
├── src/
│   └── segmentation.py      # the full analysis
├── requirements.txt
└── README.md
```

## What I would do next

- Track how customers move between segments month by month
- Test the recommended actions with an A/B test on a small group
- Build the segment overview as a Power BI dashboard for the sales team

---

**Jatin Bansal** · [LinkedIn](https://www.linkedin.com/in/jatinbansal05)
