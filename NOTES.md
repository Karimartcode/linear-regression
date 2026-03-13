# Feature Engineering Notes

## Preprocessing applied
- Standardization: `(x - mean) / std` per feature
- Outlier removal: IQR-based filtering (Q1 - 1.5*IQR, Q3 + 1.5*IQR)
- Missing values: median imputation

## Feature selection
- Pearson correlation threshold: |r| > 0.1
- VIF < 10 to avoid multicollinearity

## Train/test split
- 80/20 stratified by target quartile
