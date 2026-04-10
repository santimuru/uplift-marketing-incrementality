# Uplift Modeling: Marketing Incrementality (Hillstrom Email)

This project demonstrates **uplift / incremental impact modeling** for an email campaign A/B/C test (Men's email vs Women's email vs Control). Instead of predicting who will buy, it predicts **who should be contacted** (and with which creative) to maximize **incremental** conversions or revenue.

## Why this is different

- **Causal framing**: optimize *incrementality*, not correlation.
- **Multi-treatment policy**: choose among **No email / Men's / Women's** per customer.
- **Business-ready**: include **email cost** and estimate **incremental value** of a targeting policy.

## Dataset

Source: Kevin Hillstrom — *MineThatData E-Mail Analytics and Data Mining Challenge* (CSV). Download link is referenced in the original blog post.

## Quickstart

1) Create environment and install deps:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

2) Train models (downloads dataset, trains, saves artifacts):

```bash
python train.py
```

3) Run the Streamlit demo:

```bash
streamlit run app.py
```

## Streamlit Cloud

- Ensure `requirements.txt` is present (it is).
- Make sure `train.py` has been run and artifacts exist (or run training in the cloud as a one-off).

## Repo structure

- `app.py`: Streamlit app (policy simulator + uplift curves + scoring)
- `train.py`: training pipeline (download → preprocess → train → evaluate → save artifacts)
- `src/`: reusable modules (data, features, policy evaluation)

