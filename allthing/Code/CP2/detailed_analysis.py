import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb
import lightgbm as lgb

def prepare_data(df, has_date=True):
    """準備資料用於模型訓練"""
    if has_date and 'date' in df.columns:
        # 提取日期特徵
        df['date'] = pd.to_datetime(df['date'])
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['dayofweek'] = df['date'].dt.dayofweek
        df['dayofyear'] = df['date'].dt.dayofyear
        
        # 移除日期欄位
        df = df.drop('date', axis=1)
    
    # 分離特徵和目標變數
    X = df.drop('pm25', axis=1)
    y = df['pm25']
    
    return X, y

def analyze_negative_improvements():
    """分析為什麼會出現負的改善值"""
    
    print("=== 分析負改善值的原因 ===\n")
    
    # 載入資料
    train_selective = pd.read_csv('../datasets/train_dataset_selective.csv')
    train_with_lags = pd.read_csv('../datasets/train_dataset_selective_with_lags.csv')
    test_selective = pd.read_csv('../datasets/test_dataset_selective.csv')
    test_with_lags = pd.read_csv('../datasets/test_dataset_selective_with_lags.csv')
    
    print(f"選擇性特徵工程訓練資料: {train_selective.shape}")
    print(f"選擇性+延遲特徵訓練資料: {train_with_lags.shape}")
    print(f"選擇性特徵工程測試資料: {test_selective.shape}")
    print(f"選擇性+延遲特徵測試資料: {test_with_lags.shape}")
    
    # 檢查特徵數量
    print(f"\n選擇性特徵工程特徵數: {train_selective.shape[1] - 1}")  # 減去目標變數
    print(f"選擇性+延遲特徵特徵數: {train_with_lags.shape[1] - 1}")  # 減去目標變數
    
    # 檢查延遲特徵的變異性
    print("\n=== 延遲特徵變異性分析 ===")
    lag3_var = train_with_lags['lag_3'].var()
    lag7_var = train_with_lags['lag_7'].var()
    print(f"lag_3 變異數: {lag3_var:.4f}")
    print(f"lag_7 變異數: {lag7_var:.4f}")
    
    # 檢查延遲特徵與其他特徵的共線性
    print("\n=== 共線性分析 ===")
    numeric_cols = train_with_lags.select_dtypes(include=[np.number]).columns
    corr_matrix = train_with_lags[numeric_cols].corr()
    
    # 找出與延遲特徵高度相關的特徵
    high_corr_lag3 = corr_matrix['lag_3'][abs(corr_matrix['lag_3']) > 0.7].drop('lag_3')
    high_corr_lag7 = corr_matrix['lag_7'][abs(corr_matrix['lag_7']) > 0.7].drop('lag_7')
    
    print("與 lag_3 高度相關的特徵 (>0.7):")
    print(high_corr_lag3)
    print("\n與 lag_7 高度相關的特徵 (>0.7):")
    print(high_corr_lag7)
    
    # 測試簡單模型
    print("\n=== 簡單模型測試 ===")
    
    # 準備資料
    X_selective, y_selective = prepare_data(train_selective.copy())
    X_with_lags, y_with_lags = prepare_data(train_with_lags.copy())
    X_test_selective, y_test_selective = prepare_data(test_selective.copy())
    X_test_with_lags, y_test_with_lags = prepare_data(test_with_lags.copy())
    
    # 測試線性回歸
    lr_selective = LinearRegression()
    lr_with_lags = LinearRegression()
    
    lr_selective.fit(X_selective, y_selective)
    lr_with_lags.fit(X_with_lags, y_with_lags)
    
    pred_selective = lr_selective.predict(X_test_selective)
    pred_with_lags = lr_with_lags.predict(X_test_with_lags)
    
    r2_selective = r2_score(y_test_selective, pred_selective)
    r2_with_lags = r2_score(y_test_with_lags, pred_with_lags)
    
    print(f"線性回歸 - 選擇性特徵工程 R2: {r2_selective:.4f}")
    print(f"線性回歸 - 選擇性+延遲特徵 R2: {r2_with_lags:.4f}")
    print(f"改善: {r2_with_lags - r2_selective:.4f}")
    
    # 檢查特徵重要性
    print("\n=== 特徵重要性分析 ===")
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_with_lags, y_with_lags)
    
    feature_importance = pd.DataFrame({
        'feature': X_with_lags.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("前10個最重要的特徵:")
    print(feature_importance.head(10))
    
    # 檢查延遲特徵的重要性排名
    lag3_rank = feature_importance[feature_importance['feature'] == 'lag_3'].index[0] + 1
    lag7_rank = feature_importance[feature_importance['feature'] == 'lag_7'].index[0] + 1
    total_features = len(feature_importance)
    
    print(f"\nlag_3 重要性排名: {lag3_rank}/{total_features}")
    print(f"lag_7 重要性排名: {lag7_rank}/{total_features}")
    
    # 檢查過擬合
    print("\n=== 過擬合檢查 ===")
    train_pred_selective = lr_selective.predict(X_selective)
    train_pred_with_lags = lr_with_lags.predict(X_with_lags)
    
    train_r2_selective = r2_score(y_selective, train_pred_selective)
    train_r2_with_lags = r2_score(y_with_lags, train_pred_with_lags)
    
    print(f"訓練集 R2 - 選擇性特徵工程: {train_r2_selective:.4f}")
    print(f"訓練集 R2 - 選擇性+延遲特徵: {train_r2_with_lags:.4f}")
    print(f"測試集 R2 - 選擇性特徵工程: {r2_selective:.4f}")
    print(f"測試集 R2 - 選擇性+延遲特徵: {r2_with_lags:.4f}")
    
    # 計算過擬合程度
    overfitting_selective = train_r2_selective - r2_selective
    overfitting_with_lags = train_r2_with_lags - r2_with_lags
    
    print(f"\n過擬合程度 - 選擇性特徵工程: {overfitting_selective:.4f}")
    print(f"過擬合程度 - 選擇性+延遲特徵: {overfitting_with_lags:.4f}")

if __name__ == "__main__":
    analyze_negative_improvements()
