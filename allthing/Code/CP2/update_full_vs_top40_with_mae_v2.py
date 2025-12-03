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

def calculate_mae_for_comparison():
    """計算完整特徵和前40個特徵的MAE值"""
    
    print("正在計算MAE值...")
    
    # 載入資料
    train_with_lags = pd.read_csv('../datasets/train_dataset_selective_with_lags.csv')
    test_with_lags = pd.read_csv('../datasets/test_dataset_selective_with_lags.csv')
    
    # 獲取前40個特徵
    top_40_features = get_top40_features()
    
    # 準備完整特徵資料
    X_train_full, y_train_full = prepare_data(train_with_lags.copy())
    X_test_full, y_test_full = prepare_data(test_with_lags.copy())
    
    # 準備前40個特徵資料
    available_features = [f for f in top_40_features if f in X_train_full.columns]
    X_train_top40 = X_train_full[available_features]
    X_test_top40 = X_test_full[available_features]
    
    print(f"使用 {len(available_features)} 個前40特徵")
    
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
        print(f"計算 {model_name} 的MAE...")
        
        # 完整特徵
        model.fit(X_train_full, y_train_full)
        y_pred_full = model.predict(X_test_full)
        mae_full = mean_absolute_error(y_test_full, y_pred_full)
        
        # 前40個特徵
        model.fit(X_train_top40, y_train_full)
        y_pred_top40 = model.predict(X_test_top40)
        mae_top40 = mean_absolute_error(y_test_full, y_pred_top40)
        
        # 計算改善
        mae_improvement = mae_full - mae_top40  # 正數表示MAE降低，即改善
        
        results.append({
            'Model': model_name,
            'MAE_Full': mae_full,
            'MAE_Top40': mae_top40,
            'MAE_Improvement': mae_improvement
        })
        
        print(f"  {model_name}: 完整特徵 MAE = {mae_full:.4f}, 前40特徵 MAE = {mae_top40:.4f}, 改善 = {mae_improvement:+.4f}")
    
    return results

def create_updated_comparison():
    """創建包含MAE的更新比較檔案"""
    
    print("正在創建包含MAE的比較檔案...")
    
    # 載入現有的R2比較結果
    try:
        r2_df = pd.read_csv('../results/full_vs_top40_comparison.csv')
        print("已載入現有R2比較結果")
    except:
        print("無法載入現有R2比較結果，將創建新檔案")
        r2_df = pd.DataFrame()
    
    # 計算MAE值
    mae_results = calculate_mae_for_comparison()
    mae_df = pd.DataFrame(mae_results)
    
    # 合併結果
    if not r2_df.empty:
        # 合併R2和MAE結果
        updated_df = pd.merge(r2_df, mae_df, on='Model', how='outer')
    else:
        updated_df = mae_df
    
    # 重新排列欄位順序
    column_order = ['Model', 'Selective_with_Lags_R2_Full', 'Selective_with_Lags_R2_Top40', 'Improvement', 
                   'MAE_Full', 'MAE_Top40', 'MAE_Improvement']
    
    # 只保留存在的欄位
    available_columns = [col for col in column_order if col in updated_df.columns]
    updated_df = updated_df[available_columns]
    
    # 儲存更新後的結果
    updated_df.to_csv('../results/full_vs_top40_comparison_with_mae.csv', index=False)
    
    print(f"\n更新後的比較結果:")
    print(updated_df.round(4))
    
    print(f"\n結果已儲存至: results/full_vs_top40_comparison_with_mae.csv")
    
    return updated_df

if __name__ == "__main__":
    # 創建包含MAE的比較檔案
    updated_results = create_updated_comparison()
    
    print("\n完成！已成功創建包含MAE數值的比較檔案。")
