# Data

The raw Lending Club dataset is not included in this repository (file size ~1.7GB).

## Download

1. Go to: https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv
2. Download `accepted_2007_to_2018Q4.csv`
3. Place it in this `data/` directory

The pipeline uses only loans issued in 2018 (~63,000 rows after filtering).

## Data Dictionary

Key variables used in this study:

| Variable | Description |
|----------|-------------|
| `loan_amnt` | Requested loan amount |
| `term` | Repayment term (36 or 60 months) |
| `int_rate` | Interest rate assigned by Lending Club |
| `grade` | Lending Club internal risk grade (A–G) |
| `dti` | Debt-to-income ratio |
| `annual_inc` | Self-reported annual income |
| `home_ownership` | RENT / MORTGAGE / OWN |
| `purpose` | Loan purpose (debt consolidation, etc.) |
| `emp_length` | Employment length in years |
| `loan_status` | Final outcome (Fully Paid / Charged Off / etc.) |

`zip_code` is loaded but used only for future graph construction experiments —
it is not included as a model feature.
