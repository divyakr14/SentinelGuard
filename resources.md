# Resources

## GitHub (reference end-to-end systems)
- github.com/AmirhosseinHonardoust/Financial-Fraud-Risk-Engine
- github.com/RP-333/Fraud-Analytics-with-AI-ML
- github.com/krishkumarhere/FinGuard-AI

## Video tutorials (search these titles on YouTube - verify links before use)
- Credit Card Fraud Detection - ML Project
- Fraud Detection Using Machine Learning
- Fraud Detection with Imbalanced Data
- Fraud Detection with XGBoost

## Datasets (free)
- Kaggle: Credit Card Fraud Detection (ULB)
- Kaggle: IEEE-CIS Fraud Detection
- Synthetic generator included: `python -m src.data_generator`

## AWS free tier
- SageMaker Studio Lab (free GPU) for GNN training
- Lambda (1M free requests/month) + API Gateway
- S3 (5 GB) for model artifacts
- CloudWatch basic metrics

## Architecture
```
transactions -> features -> XGBoost (+SHAP) -> threshold -> FastAPI/Lambda -> Streamlit
                                      |                          |
                         IsolationForest/AE, GNN           Prometheus -> Grafana
                                      |
                              drift (PSI/KS/Evidently) -> retrain / River online learning
```
