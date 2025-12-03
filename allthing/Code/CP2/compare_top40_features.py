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

def get_top40_features():
    """獲取前40個最重要的特徵"""
    
    # 載入資料
    train_with_lags = pd.read_csv('../datasets/train_dataset_selective_with_lags.csv')
    
    # 準備資料
    X_train, y_train = prepare_data(train_with_lags.copy())
    
    # 使用隨機森林計算特徵重要性
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    # 創建特徵重要性 DataFrame
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # 獲取前40個特徵
    top_40_features = feature_importance.head(40)['feature'].tolist()
    
    return top_40_features

def create_top40_datasets():
    """創建前40個特徵的資料集"""
    
    print("正在創建前40個特徵的資料集...")
    
    # 獲取前40個特徵
    top_40_features = get_top40_features()
    
    # 載入原始資料
    train_with_lags = pd.read_csv('../datasets/train_dataset_selective_with_lags.csv')
    test_with_lags = pd.read_csv('../datasets/test_dataset_selective_with_lags.csv')
    train_selective = pd.read_csv('../datasets/train_dataset_selective.csv')
    test_selective = pd.read_csv('../datasets/test_dataset_selective.csv')
    train_clean = pd.read_csv('../datasets/train_dataset_clean.csv')
    test_clean = pd.read_csv('../datasets/test_dataset_clean.csv')
    train_original = pd.read_csv('../datasets/train_dataset.csv')
    test_original = pd.read_csv('../datasets/test_dataset.csv')
    
    # 創建前40個特徵的資料集
    datasets = {
        'Original': (train_original, test_original),
        'Basic_FE': (train_clean, test_clean),
        'Selective_FE': (train_selective, test_selective),
        'Selective_with_Lags': (train_with_lags, test_with_lags)
    }
    
    top40_datasets = {}
    
    for name, (train_df, test_df) in datasets.items():
        # 準備資料
        train_prepared = prepare_data(train_df.copy())
        test_prepared = prepare_data(test_df.copy())
        
        # 檢查哪些特徵在前40個中
        available_features = [f for f in top_40_features if f in train_prepared[0].columns]
        
        if available_features:
            # 創建前40個特徵的資料集
            train_top40 = train_prepared[0][available_features].copy()
            train_top40['pm25'] = train_prepared[1]
            
            test_top40 = test_prepared[0][available_features].copy()
            test_top40['pm25'] = test_prepared[1]
            
            top40_datasets[name] = (train_top40, test_top40)
            
            print(f"{name}: 使用 {len(available_features)} 個前40特徵")
        else:
            print(f"{name}: 沒有可用的前40特徵")
    
    return top40_datasets

def compare_models_with_top40():
    """使用前40個特徵比較模型"""
    
    print("\n=== 前40個特徵模型比較 ===\n")
    
    # 創建前40個特徵的資料集
    top40_datasets = create_top40_datasets()
    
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
        
        for dataset_name, (train_df, test_df) in top40_datasets.items():
            try:
                # 準備資料
                X_train, y_train = prepare_data(train_df.copy(), has_date=False)
                X_test, y_test = prepare_data(test_df.copy(), has_date=False)
                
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
                
                print(f"  {dataset_name}: R2 = {r2:.4f}")
                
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
    if 'Original_R2' in results_df.columns and 'Basic_FE_R2' in results_df.columns:
        results_df['Basic_Improvement'] = results_df['Basic_FE_R2'] - results_df['Original_R2']
    if 'Selective_FE_R2' in results_df.columns:
        results_df['Selective_Improvement'] = results_df['Selective_FE_R2'] - results_df['Original_R2']
    if 'Selective_with_Lags_R2' in results_df.columns:
        results_df['Selective_with_Lags_Improvement'] = results_df['Selective_with_Lags_R2'] - results_df['Original_R2']
    
    if 'Basic_FE_R2' in results_df.columns and 'Selective_FE_R2' in results_df.columns:
        results_df['Selective_vs_Basic'] = results_df['Selective_FE_R2'] - results_df['Basic_FE_R2']
    if 'Selective_FE_R2' in results_df.columns and 'Selective_with_Lags_R2' in results_df.columns:
        results_df['Selective_with_Lags_vs_Selective'] = results_df['Selective_with_Lags_R2'] - results_df['Selective_FE_R2']
    
    # 儲存結果
    results_df.to_csv('../results/top40_features_comparison.csv', index=False)
    
    print(f"\n結果已儲存至: results/top40_features_comparison.csv")
    
    # 顯示摘要
    print("\n=== 前40個特徵模型表現摘要 ===")
    r2_columns = [col for col in results_df.columns if col.endswith('_R2')]
    print(results_df[['Model'] + r2_columns].round(4))
    
    print("\n=== 改善幅度摘要 ===")
    improvement_columns = [col for col in results_df.columns if 'Improvement' in col or 'vs_' in col]
    if improvement_columns:
        print(results_df[['Model'] + improvement_columns].round(4))
    
    return results_df

def compare_with_full_features():
    """比較前40個特徵與完整特徵的表現"""
    
    print("\n=== 前40個特徵 vs 完整特徵比較 ===\n")
    
    # 載入完整特徵的結果
    try:
        full_results = pd.read_csv('../results/selective_comparison_results.csv')
        print("已載入完整特徵比較結果")
    except:
        print("無法載入完整特徵比較結果，跳過比較")
        return
    
    # 載入前40個特徵的結果
    try:
        top40_results = pd.read_csv('../results/top40_features_comparison.csv')
        print("已載入前40個特徵比較結果")
    except:
        print("無法載入前40個特徵比較結果")
        return
    
    # 比較 Selective_with_Lags 的表現
    if 'Selective_with_Lags_R2' in full_results.columns and 'Selective_with_Lags_R2' in top40_results.columns:
        print("\nSelective_with_Lags 比較:")
        print("-" * 50)
        
        comparison = pd.merge(
            full_results[['Model', 'Selective_with_Lags_R2']], 
            top40_results[['Model', 'Selective_with_Lags_R2']], 
            on='Model', 
            suffixes=('_Full', '_Top40')
        )
        
        comparison['Improvement'] = comparison['Selective_with_Lags_R2_Top40'] - comparison['Selective_with_Lags_R2_Full']
        
        print(comparison[['Model', 'Selective_with_Lags_R2_Full', 'Selective_with_Lags_R2_Top40', 'Improvement']].round(4))
        
        # 儲存比較結果
        comparison.to_csv('../results/full_vs_top40_comparison.csv', index=False)
        print(f"\n比較結果已儲存至: results/full_vs_top40_comparison.csv")

if __name__ == "__main__":
    # 比較前40個特徵的模型
    top40_results = compare_models_with_top40()
    
    # 與完整特徵比較
    compare_with_full_features()
    
    print("\n完成！已進行前40個特徵的模型比較。")
