import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

def feature_selection_analysis():
    """分析並選擇最重要的特徵"""
    
    print("=== 特徵選擇分析 ===\n")
    
    # 載入資料
    train_with_lags = pd.read_csv('../datasets/train_dataset_selective_with_lags.csv')
    test_with_lags = pd.read_csv('../datasets/test_dataset_selective_with_lags.csv')
    
    # 準備資料
    def prepare_data(df):
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df['year'] = df['date'].dt.year
            df['month'] = df['date'].dt.month
            df['day'] = df['date'].dt.day
            df['dayofweek'] = df['date'].dt.dayofweek
            df['dayofyear'] = df['date'].dt.dayofyear
            df = df.drop('date', axis=1)
        
        X = df.drop('pm25', axis=1)
        y = df['pm25']
        return X, y
    
    X_train, y_train = prepare_data(train_with_lags.copy())
    X_test, y_test = prepare_data(test_with_lags.copy())
    
    print(f"原始特徵數量: {X_train.shape[1]}")
    
    # 方法1: 基於隨機森林特徵重要性
    print("\n=== 方法1: 隨機森林特徵重要性選擇 ===")
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("特徵重要性排名 (前20個):")
    print(feature_importance.head(20))
    
    # 選擇前N個最重要的特徵
    for n_features in [30, 40, 50]:
        top_features = feature_importance.head(n_features)['feature'].tolist()
        
        X_train_selected = X_train[top_features]
        X_test_selected = X_test[top_features]
        
        # 測試線性回歸
        lr = LinearRegression()
        lr.fit(X_train_selected, y_train)
        
        train_r2 = r2_score(y_train, lr.predict(X_train_selected))
        test_r2 = r2_score(y_test, lr.predict(X_test_selected))
        
        print(f"\n選擇前 {n_features} 個特徵:")
        print(f"  訓練 R2: {train_r2:.4f}")
        print(f"  測試 R2: {test_r2:.4f}")
        print(f"  過擬合程度: {train_r2 - test_r2:.4f}")
        
        # 檢查是否包含延遲特徵
        has_lag3 = 'lag_3' in top_features
        has_lag7 = 'lag_7' in top_features
        print(f"  包含 lag_3: {has_lag3}")
        print(f"  包含 lag_7: {has_lag7}")
    
    # 方法2: 基於統計檢驗的特徵選擇
    print("\n=== 方法2: 統計檢驗特徵選擇 ===")
    selector = SelectKBest(score_func=f_regression, k=50)
    X_selected = selector.fit_transform(X_train, y_train)
    selected_features = X_train.columns[selector.get_support()].tolist()
    
    print(f"統計檢驗選擇的特徵數量: {len(selected_features)}")
    print("是否包含延遲特徵:")
    print(f"  包含 lag_3: {'lag_3' in selected_features}")
    print(f"  包含 lag_7: {'lag_7' in selected_features}")
    
    # 測試統計檢驗選擇的特徵
    X_test_selected = X_test[selected_features]
    lr = LinearRegression()
    lr.fit(X_selected, y_train)
    
    train_r2 = r2_score(y_train, lr.predict(X_selected))
    test_r2 = r2_score(y_test, lr.predict(X_test_selected))
    
    print(f"\n統計檢驗選擇結果:")
    print(f"  訓練 R2: {train_r2:.4f}")
    print(f"  測試 R2: {test_r2:.4f}")
    print(f"  過擬合程度: {train_r2 - test_r2:.4f}")
    
    return feature_importance, selected_features

def create_optimized_dataset():
    """創建優化的資料集"""
    
    print("\n=== 創建優化資料集 ===")
    
    # 載入原始資料
    train_with_lags = pd.read_csv('../datasets/train_dataset_selective_with_lags.csv')
    test_with_lags = pd.read_csv('../datasets/test_dataset_selective_with_lags.csv')
    
    # 準備資料
    def prepare_data(df):
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df['year'] = df['date'].dt.year
            df['month'] = df['date'].dt.month
            df['day'] = df['date'].dt.day
            df['dayofweek'] = df['date'].dt.dayofweek
            df['dayofyear'] = df['date'].dt.dayofyear
            df = df.drop('date', axis=1)
        return df
    
    train_df = prepare_data(train_with_lags.copy())
    test_df = prepare_data(test_with_lags.copy())
    
    # 使用隨機森林選擇前40個最重要的特徵
    X_train = train_df.drop('pm25', axis=1)
    y_train = train_df['pm25']
    
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # 選擇前40個特徵
    top_40_features = feature_importance.head(40)['feature'].tolist()
    
    # 創建優化資料集
    train_optimized = train_df[top_40_features + ['pm25']].copy()
    test_optimized = test_df[top_40_features + ['pm25']].copy()
    
    # 儲存優化資料集
    train_optimized.to_csv('../datasets/train_dataset_optimized.csv', index=False)
    test_optimized.to_csv('../datasets/test_dataset_optimized.csv', index=False)
    
    print(f"優化資料集已儲存:")
    print(f"  特徵數量: {len(top_40_features)}")
    print(f"  包含 lag_3: {'lag_3' in top_40_features}")
    print(f"  包含 lag_7: {'lag_7' in top_40_features}")
    
    return top_40_features

if __name__ == "__main__":
    # 分析特徵選擇
    feature_importance, selected_features = feature_selection_analysis()
    
    # 創建優化資料集
    top_features = create_optimized_dataset()
    
    print("\n完成！已分析特徵選擇並創建優化資料集。")
