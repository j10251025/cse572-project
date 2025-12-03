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
    train_enhanced = train_enhanced.fillna(method='bfill').fillna(method='ffill')
    test_enhanced = test_enhanced.fillna(method='bfill').fillna(method='ffill')
    
    print(f"增強後訓練資料集: {train_enhanced.shape}")
    print(f"增強後測試資料集: {test_enhanced.shape}")
    
    # 儲存增強後的資料集
    train_enhanced.to_csv('../datasets/train_dataset_selective_with_lags.csv', index=False)
    test_enhanced.to_csv('../datasets/test_dataset_selective_with_lags.csv', index=False)
    
    print("已儲存增強後的資料集:")
    print("- datasets/train_dataset_selective_with_lags.csv")
    print("- datasets/test_dataset_selective_with_lags.csv")
    
    return train_enhanced, test_enhanced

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

def evaluate_models():
    """評估不同資料集的模型表現"""
    
    print("\n正在評估模型表現...")
    
    # 載入不同版本的資料集
    datasets = {
        'Original': ('../datasets/train_dataset.csv', '../datasets/test_dataset.csv'),
        'Basic_FE': ('../datasets/train_dataset_clean.csv', '../datasets/test_dataset_clean.csv'),
        'Selective_FE': ('../datasets/train_dataset_selective.csv', '../datasets/test_dataset_selective.csv'),
        'Selective_with_Lags': ('../datasets/train_dataset_selective_with_lags.csv', '../datasets/test_dataset_selective_with_lags.csv')
    }
    
    # 定義模型
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.5),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'SVR': SVR(kernel='rbf', C=1.0),
        'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42),
        'LGBM Regressor': lgb.LGBMRegressor(n_estimators=100, random_state=42, verbose=-1)
    }
    
    results = []
    
    for model_name, model in models.items():
        print(f"\n評估模型: {model_name}")
        
        model_results = {'Model': model_name}
        
        for dataset_name, (train_path, test_path) in datasets.items():
            try:
                # 載入資料
                train_df = pd.read_csv(train_path)
                test_df = pd.read_csv(test_path)
                
                # 準備資料
                X_train, y_train = prepare_data(train_df.copy())
                X_test, y_test = prepare_data(test_df.copy())
                
                # 訓練模型
                model.fit(X_train, y_train)
                
                # 預測
                y_pred = model.predict(X_test)
                
                # 計算指標
                r2 = r2_score(y_test, y_pred)
                mse = mean_squared_error(y_test, y_pred)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_test, y_pred)
                
                model_results[f'{dataset_name}_R2'] = r2
                model_results[f'{dataset_name}_MSE'] = mse
                model_results[f'{dataset_name}_RMSE'] = rmse
                model_results[f'{dataset_name}_MAE'] = mae
                
                print(f"  {dataset_name}: R² = {r2:.4f}")
                
            except Exception as e:
                print(f"  {dataset_name}: 錯誤 - {str(e)}")
                model_results[f'{dataset_name}_R2'] = np.nan
                model_results[f'{dataset_name}_MSE'] = np.nan
                model_results[f'{dataset_name}_RMSE'] = np.nan
                model_results[f'{dataset_name}_MAE'] = np.nan
        
        results.append(model_results)
    
    # 轉換為 DataFrame
    results_df = pd.DataFrame(results)
    
    # 計算改善幅度
    results_df['Basic_Improvement'] = results_df['Basic_FE_R2'] - results_df['Original_R2']
    results_df['Selective_Improvement'] = results_df['Selective_FE_R2'] - results_df['Original_R2']
    results_df['Selective_with_Lags_Improvement'] = results_df['Selective_with_Lags_R2'] - results_df['Original_R2']
    results_df['Selective_vs_Basic'] = results_df['Selective_FE_R2'] - results_df['Basic_FE_R2']
    results_df['Selective_with_Lags_vs_Selective'] = results_df['Selective_with_Lags_R2'] - results_df['Selective_FE_R2']
    
    # 儲存結果
    results_df.to_csv('../results/selective_comparison_results_with_lags.csv', index=False)
    
    print(f"\n結果已儲存至: results/selective_comparison_results_with_lags.csv")
    
    # 顯示摘要
    print("\n=== 模型表現摘要 ===")
    print(results_df[['Model', 'Original_R2', 'Basic_FE_R2', 'Selective_FE_R2', 'Selective_with_Lags_R2']].round(4))
    
    print("\n=== 改善幅度摘要 ===")
    print(results_df[['Model', 'Basic_Improvement', 'Selective_Improvement', 'Selective_with_Lags_Improvement', 'Selective_with_Lags_vs_Selective']].round(4))
    
    return results_df

if __name__ == "__main__":
    # 添加 lag 特徵
    train_enhanced, test_enhanced = add_lag_features()
    
    # 評估模型
    results = evaluate_models()
    
    print("\n完成！已成功添加 lag_3 和 lag_7 特徵並更新比較結果。")
