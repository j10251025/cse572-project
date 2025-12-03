import pandas as pd
import numpy as np

def add_lag_features():
    """將 lag_3 和 lag_7 特徵添加到選擇性特徵工程資料集中"""
    
    print("正在載入資料集...")
    
    # 載入 lag 資料集
    train_lags = pd.read_csv('../datasets/train_with_lags.csv')
    test_lags = pd.read_csv('../datasets/test_with_lags.csv')
    
    # 載入選擇性特徵工程資料集
    train_selective = pd.read_csv('../datasets/train_dataset_selective.csv')
    test_selective = pd.read_csv('../datasets/test_dataset_selective.csv')
    
    print(f"訓練資料集 lag 版本: {train_lags.shape}")
    print(f"訓練資料集選擇性版本: {train_selective.shape}")
    print(f"測試資料集 lag 版本: {test_lags.shape}")
    print(f"測試資料集選擇性版本: {test_selective.shape}")
    
    # 提取 lag_3 和 lag_7 特徵
    lag_features = ['lag_3', 'lag_7']
    
    # 確保日期欄位存在且格式一致
    if 'date' in train_lags.columns and 'date' in train_selective.columns:
        # 使用日期作為合併鍵
        train_lags_subset = train_lags[['date'] + lag_features].copy()
        test_lags_subset = test_lags[['date'] + lag_features].copy()
        
        # 合併特徵
        train_enhanced = train_selective.merge(train_lags_subset, on='date', how='left')
        test_enhanced = test_selective.merge(test_lags_subset, on='date', how='left')
        
    else:
        # 如果沒有日期欄位，按索引合併
        train_lags_subset = train_lags[lag_features].copy()
        test_lags_subset = test_lags[lag_features].copy()
        
        train_enhanced = train_selective.copy()
        test_enhanced = test_selective.copy()
        
        train_enhanced[lag_features] = train_lags_subset
        test_enhanced[lag_features] = test_lags_subset
    
    # 處理缺失值
    train_enhanced = train_enhanced.bfill().ffill()
    test_enhanced = test_enhanced.bfill().ffill()
    
    print(f"增強後訓練資料集: {train_enhanced.shape}")
    print(f"增強後測試資料集: {test_enhanced.shape}")
    
    # 儲存增強後的資料集
    train_enhanced.to_csv('../datasets/train_dataset_selective_with_lags.csv', index=False)
    test_enhanced.to_csv('../datasets/test_dataset_selective_with_lags.csv', index=False)
    
    print("已儲存增強後的資料集:")
    print("- datasets/train_dataset_selective_with_lags.csv")
    print("- datasets/test_dataset_selective_with_lags.csv")
    
    # 顯示新增的特徵
    print(f"\n新增的特徵: {lag_features}")
    print(f"總特徵數: {train_enhanced.shape[1]}")
    
    return train_enhanced, test_enhanced

if __name__ == "__main__":
    # 添加 lag 特徵
    train_enhanced, test_enhanced = add_lag_features()
    
    print("\n完成！已成功添加 lag_3 和 lag_7 特徵。")
