import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

def show_top_40_features():
    """顯示前40個最重要的特徵及其重要性分數"""
    
    print("=== 前40個最重要的特徵 ===\n")
    
    # 載入資料
    train_with_lags = pd.read_csv('../datasets/train_dataset_selective_with_lags.csv')
    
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
    
    # 使用隨機森林計算特徵重要性
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    # 創建特徵重要性 DataFrame
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # 顯示前40個特徵
    top_40 = feature_importance.head(40)
    
    print("排名 | 特徵名稱 | 重要性分數 | 特徵類別")
    print("-" * 80)
    
    # 定義特徵類別
    feature_categories = {
        'aqi_level': '領域知識特徵',
        'wind_energy_mean': '原始特徵',
        'dayofyear_sin': '季節性特徵',
        'temp_max': '原始特徵',
        'pressure_mean_hpa_change_rate': '統計特徵',
        'dayofyear': '日期特徵',
        'wind_mean_kmh_rank': '高級特徵',
        'abs_hum_max_gm3': '原始特徵',
        'wind_mean_kmh': '原始特徵',
        'wind_mean_kmh_change_rate': '統計特徵',
        'lag_3': '延遲特徵',
        'rh_mean_change_rate': '統計特徵',
        'cloud_mean': '原始特徵',
        'wind_mean_kmh_zscore': '高級特徵',
        'temp_mean_change_rate': '統計特徵',
        'temp_range': '原始特徵',
        'wind_mean_cos': '原始特徵',
        'lag_7': '延遲特徵',
        'temp_min': '原始特徵',
        'wind_mean_sin': '原始特徵',
        'temp_wind_interaction': '交互特徵',
        'day': '日期特徵',
        'pollution_potential': '領域知識特徵',
        'temp_max_min_ratio': '交互特徵',
        'dayofyear_cos': '季節性特徵',
        'wind_calm_interaction': '交互特徵',
        'stagnation_mean': '原始特徵',
        'dpd_max': '原始特徵',
        'abs_hum_min_gm3': '原始特徵',
        'temp_mean_rank': '高級特徵',
        'temp_mean': '原始特徵',
        'temp_mean_zscore': '高級特徵',
        'month_sin': '季節性特徵',
        'temp_rh_wind_interaction': '交互特徵',
        'pressure_z_mean': '原始特徵',
        'dpd_mean': '原始特徵',
        'year': '日期特徵',
        'rh_temp_interaction': '交互特徵',
        'pressure_mean_hpa': '原始特徵',
        'dayofweek_sin': '季節性特徵'
    }
    
    for i, (_, row) in enumerate(top_40.iterrows(), 1):
        feature_name = row['feature']
        importance = row['importance']
        category = feature_categories.get(feature_name, '其他特徵')
        
        print(f"{i:2d}   | {feature_name:25s} | {importance:.6f} | {category}")
    
    # 統計各類別特徵數量
    print("\n=== 特徵類別統計 ===")
    category_counts = {}
    for _, row in top_40.iterrows():
        feature_name = row['feature']
        category = feature_categories.get(feature_name, '其他特徵')
        category_counts[category] = category_counts.get(category, 0) + 1
    
    for category, count in sorted(category_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"{category}: {count}個")
    
    # 檢查延遲特徵的排名
    print("\n=== 延遲特徵分析 ===")
    lag3_rank = top_40[top_40['feature'] == 'lag_3'].index[0] + 1 if 'lag_3' in top_40['feature'].values else "未入選"
    lag7_rank = top_40[top_40['feature'] == 'lag_7'].index[0] + 1 if 'lag_7' in top_40['feature'].values else "未入選"
    
    print(f"lag_3 排名: {lag3_rank}")
    print(f"lag_7 排名: {lag7_rank}")
    
    # 顯示延遲特徵的重要性分數
    lag3_importance = top_40[top_40['feature'] == 'lag_3']['importance'].iloc[0] if 'lag_3' in top_40['feature'].values else 0
    lag7_importance = top_40[top_40['feature'] == 'lag_7']['importance'].iloc[0] if 'lag_7' in top_40['feature'].values else 0
    
    print(f"lag_3 重要性分數: {lag3_importance:.6f}")
    print(f"lag_7 重要性分數: {lag7_importance:.6f}")
    
    # 計算前40個特徵的總重要性
    total_importance = top_40['importance'].sum()
    print(f"\n前40個特徵總重要性: {total_importance:.6f}")
    print(f"前40個特徵重要性占比: {total_importance/total_importance*100:.2f}%")
    
    return top_40

if __name__ == "__main__":
    top_features = show_top_40_features()
    
    print("\n完成！已顯示前40個最重要的特徵。")
