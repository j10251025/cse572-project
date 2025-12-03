import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler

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

def time_series_cross_validation():
    """執行時間序列交叉驗證"""
    
    print("=== 時間序列交叉驗證分析 ===\n")
    
    # 載入資料
    train_with_lags = pd.read_csv('../datasets/train_dataset_selective_with_lags.csv')
    train_selective = pd.read_csv('../datasets/train_dataset_selective.csv')
    train_clean = pd.read_csv('../datasets/train_dataset_clean.csv')
    train_original = pd.read_csv('../datasets/train_dataset.csv')
    
    # 獲取前40個特徵
    top_40_features = get_top40_features()
    
    # 準備不同版本的資料
    datasets = {
        'Original': train_original,
        'Basic_FE': train_clean,
        'Selective_FE': train_selective,
        'Selective_with_Lags': train_with_lags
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
    
    # 時間序列交叉驗證參數
    n_splits = 5
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    print(f"使用 {n_splits} 折時間序列交叉驗證")
    print(f"總樣本數: {len(train_with_lags)}")
    
    # 儲存結果
    all_results = []
    
    for dataset_name, train_df in datasets.items():
        print(f"\n=== 分析資料集: {dataset_name} ===")
        
        # 準備資料
        X, y = prepare_data(train_df.copy())
        
        # 如果是選擇性+延遲特徵，使用前40個特徵
        if dataset_name == 'Selective_with_Lags':
            available_features = [f for f in top_40_features if f in X.columns]
            X = X[available_features]
            print(f"使用前40個特徵: {len(available_features)} 個")
        
        # 標準化特徵
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        for model_name, model in models.items():
            print(f"\n評估模型: {model_name}")
            
            # 儲存每折的結果
            fold_results = []
            
            for fold, (train_idx, val_idx) in enumerate(tscv.split(X_scaled)):
                # 分割資料
                X_train_fold = X_scaled[train_idx]
                X_val_fold = X_scaled[val_idx]
                y_train_fold = y.iloc[train_idx]
                y_val_fold = y.iloc[val_idx]
                
                # 訓練模型
                model.fit(X_train_fold, y_train_fold)
                
                # 預測
                y_pred_fold = model.predict(X_val_fold)
                
                # 計算指標
                r2 = r2_score(y_val_fold, y_pred_fold)
                mse = mean_squared_error(y_val_fold, y_pred_fold)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_val_fold, y_pred_fold)
                
                fold_results.append({
                    'fold': fold + 1,
                    'r2': r2,
                    'mse': mse,
                    'rmse': rmse,
                    'mae': mae,
                    'train_size': len(train_idx),
                    'val_size': len(val_idx)
                })
                
                print(f"  Fold {fold + 1}: R2 = {r2:.4f}, MAE = {mae:.4f}, 訓練樣本 = {len(train_idx)}, 驗證樣本 = {len(val_idx)}")
            
            # 計算平均結果
            avg_r2 = np.mean([r['r2'] for r in fold_results])
            std_r2 = np.std([r['r2'] for r in fold_results])
            avg_mae = np.mean([r['mae'] for r in fold_results])
            std_mae = np.std([r['mae'] for r in fold_results])
            avg_rmse = np.mean([r['rmse'] for r in fold_results])
            std_rmse = np.std([r['rmse'] for r in fold_results])
            
            print(f"  平均結果: R2 = {avg_r2:.4f} ± {std_r2:.4f}, MAE = {avg_mae:.4f} ± {std_mae:.4f}")
            
            # 儲存結果
            all_results.append({
                'Dataset': dataset_name,
                'Model': model_name,
                'Avg_R2': avg_r2,
                'Std_R2': std_r2,
                'Avg_MAE': avg_mae,
                'Std_MAE': std_mae,
                'Avg_RMSE': avg_rmse,
                'Std_RMSE': std_rmse,
                'Fold_Results': fold_results
            })
    
    # 轉換為 DataFrame
    results_df = pd.DataFrame([{k: v for k, v in r.items() if k != 'Fold_Results'} for r in all_results])
    
    # 儲存結果
    results_df.to_csv('../results/time_series_cv_results.csv', index=False)
    
    print(f"\n結果已儲存至: results/time_series_cv_results.csv")
    
    # 顯示摘要
    print("\n=== 時間序列交叉驗證摘要 ===")
    print(results_df[['Dataset', 'Model', 'Avg_R2', 'Std_R2', 'Avg_MAE', 'Std_MAE']].round(4))
    
    return results_df

def compare_datasets_with_tscv():
    """比較不同資料集在時間序列交叉驗證下的表現"""
    
    print("\n=== 資料集比較 (時間序列交叉驗證) ===")
    
    # 載入結果
    try:
        results_df = pd.read_csv('../results/time_series_cv_results.csv')
    except:
        print("無法載入時間序列交叉驗證結果")
        return
    
    # 按資料集分組比較
    dataset_comparison = results_df.groupby('Dataset').agg({
        'Avg_R2': ['mean', 'std'],
        'Avg_MAE': ['mean', 'std']
    }).round(4)
    
    print("\n各資料集平均表現:")
    print(dataset_comparison)
    
    # 找出最佳模型
    best_models = results_df.loc[results_df.groupby('Dataset')['Avg_R2'].idxmax()]
    print("\n各資料集最佳模型 (按R2):")
    print(best_models[['Dataset', 'Model', 'Avg_R2', 'Avg_MAE']].round(4))
    
    # 比較選擇性特徵工程的效果
    print("\n=== 特徵工程效果比較 ===")
    
    # 計算相對於原始資料的改善
    original_results = results_df[results_df['Dataset'] == 'Original'].set_index('Model')
    
    for dataset in ['Basic_FE', 'Selective_FE', 'Selective_with_Lags']:
        dataset_results = results_df[results_df['Dataset'] == dataset].set_index('Model')
        
        print(f"\n{dataset} vs Original:")
        for model in dataset_results.index:
            if model in original_results.index:
                r2_improvement = dataset_results.loc[model, 'Avg_R2'] - original_results.loc[model, 'Avg_R2']
                mae_improvement = original_results.loc[model, 'Avg_MAE'] - dataset_results.loc[model, 'Avg_MAE']
                
                print(f"  {model}: R2 改善 = {r2_improvement:+.4f}, MAE 改善 = {mae_improvement:+.4f}")

def create_tscv_summary():
    """創建時間序列交叉驗證摘要"""
    
    print("\n=== 創建時間序列交叉驗證摘要 ===")
    
    # 載入結果
    try:
        results_df = pd.read_csv('../results/time_series_cv_results.csv')
    except:
        print("無法載入時間序列交叉驗證結果")
        return
    
    # 創建摘要表格
    summary_data = []
    
    for dataset in results_df['Dataset'].unique():
        dataset_results = results_df[results_df['Dataset'] == dataset]
        
        # 找出最佳模型
        best_r2_idx = dataset_results['Avg_R2'].idxmax()
        best_mae_idx = dataset_results['Avg_MAE'].idxmin()
        
        best_r2_model = dataset_results.loc[best_r2_idx]
        best_mae_model = dataset_results.loc[best_mae_idx]
        
        summary_data.append({
            'Dataset': dataset,
            'Best_R2_Model': best_r2_model['Model'],
            'Best_R2_Score': best_r2_model['Avg_R2'],
            'Best_R2_Std': best_r2_model['Std_R2'],
            'Best_MAE_Model': best_mae_model['Model'],
            'Best_MAE_Score': best_mae_model['Avg_MAE'],
            'Best_MAE_Std': best_mae_model['Std_MAE'],
            'Model_Count': len(dataset_results)
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('../results/tscv_summary.csv', index=False)
    
    print("摘要結果:")
    print(summary_df.round(4))
    print(f"\n摘要已儲存至: results/tscv_summary.csv")

if __name__ == "__main__":
    # 執行時間序列交叉驗證
    results = time_series_cross_validation()
    
    # 比較資料集
    compare_datasets_with_tscv()
    
    # 創建摘要
    create_tscv_summary()
    
    print("\n完成！已執行時間序列交叉驗證分析。")
