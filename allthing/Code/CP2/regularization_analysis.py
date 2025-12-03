import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

def regularization_analysis():
    """分析不同正則化方法的效果"""
    
    print("=== 正則化分析 ===\n")
    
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
    
    # 標準化特徵
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"特徵數量: {X_train.shape[1]}")
    print(f"訓練樣本數: {X_train.shape[0]}")
    print(f"測試樣本數: {X_test.shape[0]}")
    
    # 測試不同的正則化強度
    print("\n=== Ridge 回歸正則化分析 ===")
    alpha_values = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    
    for alpha in alpha_values:
        ridge = Ridge(alpha=alpha)
        ridge.fit(X_train_scaled, y_train)
        
        train_pred = ridge.predict(X_train_scaled)
        test_pred = ridge.predict(X_test_scaled)
        
        train_r2 = r2_score(y_train, train_pred)
        test_r2 = r2_score(y_test, test_pred)
        
        print(f"Alpha = {alpha:6.2f}: 訓練 R2 = {train_r2:.4f}, 測試 R2 = {test_r2:.4f}, 過擬合 = {train_r2 - test_r2:.4f}")
    
    print("\n=== Lasso 回歸正則化分析 ===")
    for alpha in alpha_values:
        lasso = Lasso(alpha=alpha, max_iter=10000)
        lasso.fit(X_train_scaled, y_train)
        
        train_pred = lasso.predict(X_train_scaled)
        test_pred = lasso.predict(X_test_scaled)
        
        train_r2 = r2_score(y_train, train_pred)
        test_r2 = r2_score(y_test, test_pred)
        
        # 計算非零特徵數量
        n_features = np.sum(lasso.coef_ != 0)
        
        print(f"Alpha = {alpha:6.2f}: 訓練 R2 = {train_r2:.4f}, 測試 R2 = {test_r2:.4f}, 過擬合 = {train_r2 - test_r2:.4f}, 特徵數 = {n_features}")
    
    print("\n=== ElasticNet 正則化分析 ===")
    l1_ratios = [0.1, 0.3, 0.5, 0.7, 0.9]
    
    for l1_ratio in l1_ratios:
        elastic = ElasticNet(alpha=0.1, l1_ratio=l1_ratio, max_iter=10000)
        elastic.fit(X_train_scaled, y_train)
        
        train_pred = elastic.predict(X_train_scaled)
        test_pred = elastic.predict(X_test_scaled)
        
        train_r2 = r2_score(y_train, train_pred)
        test_r2 = r2_score(y_test, test_pred)
        
        n_features = np.sum(elastic.coef_ != 0)
        
        print(f"L1 Ratio = {l1_ratio:.1f}: 訓練 R2 = {train_r2:.4f}, 測試 R2 = {test_r2:.4f}, 過擬合 = {train_r2 - test_r2:.4f}, 特徵數 = {n_features}")
    
    # 比較原始選擇性特徵工程
    print("\n=== 與原始選擇性特徵工程比較 ===")
    train_selective = pd.read_csv('../datasets/train_dataset_selective.csv')
    test_selective = pd.read_csv('../datasets/test_dataset_selective.csv')
    
    X_train_sel, y_train_sel = prepare_data(train_selective.copy())
    X_test_sel, y_test_sel = prepare_data(test_selective.copy())
    
    # 標準化
    scaler_sel = StandardScaler()
    X_train_sel_scaled = scaler_sel.fit_transform(X_train_sel)
    X_test_sel_scaled = scaler_sel.transform(X_test_sel)
    
    # 使用最佳參數
    ridge_best = Ridge(alpha=10.0)
    ridge_best.fit(X_train_sel_scaled, y_train_sel)
    
    train_pred_sel = ridge_best.predict(X_train_sel_scaled)
    test_pred_sel = ridge_best.predict(X_test_sel_scaled)
    
    train_r2_sel = r2_score(y_train_sel, train_pred_sel)
    test_r2_sel = r2_score(y_test_sel, test_pred_sel)
    
    print(f"選擇性特徵工程 (Ridge α=10.0):")
    print(f"  訓練 R2 = {train_r2_sel:.4f}")
    print(f"  測試 R2 = {test_r2_sel:.4f}")
    print(f"  過擬合 = {train_r2_sel - test_r2_sel:.4f}")
    print(f"  特徵數 = {X_train_sel.shape[1]}")

def create_regularized_models():
    """創建正則化模型比較"""
    
    print("\n=== 創建正則化模型比較 ===")
    
    # 載入資料
    train_with_lags = pd.read_csv('../datasets/train_dataset_selective_with_lags.csv')
    test_with_lags = pd.read_csv('../datasets/test_dataset_selective_with_lags.csv')
    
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
    
    # 標準化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 定義模型
    models = {
        'Ridge (α=0.1)': Ridge(alpha=0.1),
        'Ridge (α=1.0)': Ridge(alpha=1.0),
        'Ridge (α=10.0)': Ridge(alpha=10.0),
        'Lasso (α=0.1)': Lasso(alpha=0.1, max_iter=10000),
        'Lasso (α=1.0)': Lasso(alpha=1.0, max_iter=10000),
        'ElasticNet (α=0.1, l1=0.5)': ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000),
        'ElasticNet (α=1.0, l1=0.5)': ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10000),
    }
    
    results = []
    
    for model_name, model in models.items():
        model.fit(X_train_scaled, y_train)
        
        train_pred = model.predict(X_train_scaled)
        test_pred = model.predict(X_test_scaled)
        
        train_r2 = r2_score(y_train, train_pred)
        test_r2 = r2_score(y_test, test_pred)
        
        overfitting = train_r2 - test_r2
        
        # 計算非零特徵數量（對於 Lasso 和 ElasticNet）
        if hasattr(model, 'coef_'):
            n_features = np.sum(model.coef_ != 0)
        else:
            n_features = X_train.shape[1]
        
        results.append({
            'Model': model_name,
            'Train_R2': train_r2,
            'Test_R2': test_r2,
            'Overfitting': overfitting,
            'Features_Used': n_features
        })
        
        print(f"{model_name:25s}: 測試 R2 = {test_r2:.4f}, 過擬合 = {overfitting:.4f}, 特徵數 = {n_features}")
    
    # 儲存結果
    results_df = pd.DataFrame(results)
    results_df.to_csv('../results/regularization_comparison.csv', index=False)
    
    print(f"\n正則化比較結果已儲存至: results/regularization_comparison.csv")
    
    return results_df

if __name__ == "__main__":
    # 正則化分析
    regularization_analysis()
    
    # 創建正則化模型比較
    results = create_regularized_models()
    
    print("\n完成！已分析正則化方法並創建比較結果。")
