import pandas as pd
import numpy as np

def analyze_lag_features():
    """分析延遲特徵的數據質量和影響"""
    
    print("=== 延遲特徵分析 ===\n")
    
    # 載入資料
    train_selective = pd.read_csv('../datasets/train_dataset_selective.csv')
    train_with_lags = pd.read_csv('../datasets/train_dataset_selective_with_lags.csv')
    
    print(f"選擇性特徵工程資料集: {train_selective.shape}")
    print(f"選擇性+延遲特徵資料集: {train_with_lags.shape}")
    print(f"新增特徵: lag_3, lag_7")
    
    # 檢查延遲特徵的統計信息
    print("\n=== 延遲特徵統計信息 ===")
    lag_stats = train_with_lags[['lag_3', 'lag_7']].describe()
    print(lag_stats)
    
    # 檢查缺失值
    print("\n=== 缺失值檢查 ===")
    print(f"lag_3 缺失值: {train_with_lags['lag_3'].isnull().sum()}")
    print(f"lag_7 缺失值: {train_with_lags['lag_7'].isnull().sum()}")
    
    # 檢查延遲特徵與目標變數的相關性
    print("\n=== 延遲特徵與 PM2.5 相關性 ===")
    corr_lag3 = train_with_lags['lag_3'].corr(train_with_lags['pm25'])
    corr_lag7 = train_with_lags['lag_7'].corr(train_with_lags['pm25'])
    print(f"lag_3 與 PM2.5 相關性: {corr_lag3:.4f}")
    print(f"lag_7 與 PM2.5 相關性: {corr_lag7:.4f}")
    
    # 檢查延遲特徵的分布
    print("\n=== 延遲特徵分布檢查 ===")
    print("lag_3 唯一值數量:", train_with_lags['lag_3'].nunique())
    print("lag_7 唯一值數量:", train_with_lags['lag_7'].nunique())
    
    # 檢查是否有異常值
    print("\n=== 異常值檢查 ===")
    q1_lag3 = train_with_lags['lag_3'].quantile(0.25)
    q3_lag3 = train_with_lags['lag_3'].quantile(0.75)
    iqr_lag3 = q3_lag3 - q1_lag3
    outliers_lag3 = ((train_with_lags['lag_3'] < q1_lag3 - 1.5 * iqr_lag3) | 
                     (train_with_lags['lag_3'] > q3_lag3 + 1.5 * iqr_lag3)).sum()
    
    q1_lag7 = train_with_lags['lag_7'].quantile(0.25)
    q3_lag7 = train_with_lags['lag_7'].quantile(0.75)
    iqr_lag7 = q3_lag7 - q1_lag7
    outliers_lag7 = ((train_with_lags['lag_7'] < q1_lag7 - 1.5 * iqr_lag7) | 
                     (train_with_lags['lag_7'] > q3_lag7 + 1.5 * iqr_lag7)).sum()
    
    print(f"lag_3 異常值數量: {outliers_lag3}")
    print(f"lag_7 異常值數量: {outliers_lag7}")
    
    # 檢查延遲特徵是否與其他特徵高度相關
    print("\n=== 延遲特徵與其他特徵相關性 ===")
    numeric_cols = train_with_lags.select_dtypes(include=[np.number]).columns
    lag_corr = train_with_lags[numeric_cols].corr()[['lag_3', 'lag_7']].abs().sort_values('lag_3', ascending=False)
    print("與 lag_3 最相關的特徵 (前10個):")
    print(lag_corr['lag_3'].head(10))
    
    print("\n與 lag_7 最相關的特徵 (前10個):")
    print(lag_corr['lag_7'].head(10))
    
    # 檢查延遲特徵的變化
    print("\n=== 延遲特徵變化分析 ===")
    print("lag_3 變化範圍:", train_with_lags['lag_3'].max() - train_with_lags['lag_3'].min())
    print("lag_7 變化範圍:", train_with_lags['lag_7'].max() - train_with_lags['lag_7'].min())
    
    # 檢查延遲特徵是否為常數
    print("\n=== 常數特徵檢查 ===")
    print("lag_3 是否為常數:", train_with_lags['lag_3'].nunique() == 1)
    print("lag_7 是否為常數:", train_with_lags['lag_7'].nunique() == 1)
    
    if train_with_lags['lag_3'].nunique() == 1:
        print(f"lag_3 常數值: {train_with_lags['lag_3'].iloc[0]}")
    if train_with_lags['lag_7'].nunique() == 1:
        print(f"lag_7 常數值: {train_with_lags['lag_7'].iloc[0]}")

if __name__ == "__main__":
    analyze_lag_features()
