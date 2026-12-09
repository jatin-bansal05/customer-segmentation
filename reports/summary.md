# Customer Segmentation - Results

- Transactions analysed after cleaning: **779,425**
- Customers segmented: **5,796** (82 extreme outliers removed)
- Period: 01 Dec 2009 to 09 Dec 2011
- Segments used: **k = 4** (highest silhouette score was at k = 2)

## Segments

| Segment | Customers | % customers | % revenue | Avg days since last order | Avg orders | Avg spend |
|---|---|---|---|---|---|---|
| Champions | 1,280 | 22.1% | 65.3% | 30.9 | 14.1 | 5,824 |
| New / Promising | 1,194 | 20.6% | 8.2% | 29.9 | 2.8 | 784 |
| At Risk (High Value) | 1,444 | 24.9% | 21.6% | 243.9 | 4.7 | 1,709 |
| Lost / Hibernating | 1,878 | 32.4% | 5.0% | 401.0 | 1.3 | 302 |

## Recommended actions

- **Champions:** Reward them: early access to new products, loyalty perks, ask for reviews and referrals.
- **New / Promising:** Turn them into regulars: welcome series, second-order discount and product recommendations.
- **At Risk (High Value):** Win them back first: personal outreach and a strong, time-limited offer - they used to spend a lot.
- **Lost / Hibernating:** Low-cost reactivation email only; if there is no response, stop spending marketing budget on them.

## Data cleaning

- raw rows: 1,067,371
- after removing rows without customer ID: 824,364
- after removing cancellations: 805,620
- after removing returns and zero prices: 805,549
- after removing duplicates: 779,425