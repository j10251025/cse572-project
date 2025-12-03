import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("=== 選擇性特徵工程 ===\n")

def create_selective_features(df, is_training=True):
    """
    創建選擇性的特徵工程
    只保留：
    - 時間序列特徵：全部不保留
    - 統計特徵：只保留變化率 (temp_mean_change_rate, rh_mean_change_rate, wind_mean_kmh_change_rate, pressure_mean_hpa_change_rate)
    - 其他特徵：只保留 year, month, day
    """
    data = df.copy()
    data['date'] = pd.to_datetime(data['date'])
    
    # 排序確保時間序列正確
    data = data.sort_values('date').reset_index(drop=True)
    
    print(f"原始特徵數量: {data.shape[1] - 1}")  # -1 for target variable
    
    # 1. 時間序列特徵 - 全部不保留
    print("1. 時間序列特徵 - 全部不保留")
    
    # 2. 季節性特徵
    print("2. 添加季節性特徵...")
    
    # 月份和日期的sin/cos變換
    data['month_sin'] = np.sin(2 * np.pi * data['date'].dt.month / 12)
    data['month_cos'] = np.cos(2 * np.pi * data['date'].dt.month / 12)
    data['dayofyear_sin'] = np.sin(2 * np.pi * data['date'].dt.dayofyear / 365)
    data['dayofyear_cos'] = np.cos(2 * np.pi * data['date'].dt.dayofyear / 365)
    data['dayofweek_sin'] = np.sin(2 * np.pi * data['date'].dt.dayofweek / 7)
    data['dayofweek_cos'] = np.cos(2 * np.pi * data['date'].dt.dayofweek / 7)
    
    # 季節分類
    def get_season(month):
        if month in [12, 1, 2]:
            return 0  # 冬季
        elif month in [3, 4, 5]:
            return 1  # 春季
        elif month in [6, 7, 8]:
            return 2  # 夏季
        else:
            return 3  # 秋季
    
    data['season'] = data['date'].dt.month.apply(get_season)
    
    # 3. 交互特徵
    print("3. 添加交互特徵...")
    
    # 溫度相關交互
    if 'temp_mean' in data.columns and 'wind_mean_kmh' in data.columns:
        data['temp_wind_interaction'] = data['temp_mean'] * data['wind_mean_kmh']
    if 'temp_max' in data.columns and 'temp_min' in data.columns:
        data['temp_max_min_ratio'] = data['temp_max'] / (data['temp_min'] + 1e-8)
    
    # 濕度相關交互
    if 'rh_mean' in data.columns and 'pressure_mean_hpa' in data.columns:
        data['rh_pressure_interaction'] = data['rh_mean'] * data['pressure_mean_hpa']
    if 'rh_mean' in data.columns and 'temp_mean' in data.columns:
        data['rh_temp_interaction'] = data['rh_mean'] * data['temp_mean']
    
    # 風力相關交互
    if 'wind_mean_kmh' in data.columns and 'calm_hours' in data.columns:
        data['wind_calm_interaction'] = data['wind_mean_kmh'] * data['calm_hours']
    
    # 三元交互
    if all(col in data.columns for col in ['temp_mean', 'rh_mean', 'wind_mean_kmh']):
        data['temp_rh_wind_interaction'] = data['temp_mean'] * data['rh_mean'] * data['wind_mean_kmh']
    
    # 4. 統計特徵 - 只保留變化率
    print("4. 添加統計特徵 - 只保留變化率...")
    
    # 只添加變化率
    numeric_cols = ['temp_mean', 'rh_mean', 'wind_mean_kmh', 'pressure_mean_hpa']
    for col in numeric_cols:
        if col in data.columns:
            data[f'{col}_change_rate'] = data[col].pct_change()
    
    # 5. 領域知識特徵
    print("5. 添加領域知識特徵...")
    
    # 空氣品質等級
    def get_aqi_level(pm25):
        if pd.isna(pm25):
            return 0
        if pm25 <= 35:
            return 1  # 優
        elif pm25 <= 75:
            return 2  # 良
        elif pm25 <= 115:
            return 3  # 輕度污染
        elif pm25 <= 150:
            return 4  # 中度污染
        else:
            return 5  # 重度污染
    
    data['aqi_level'] = data['pm25'].apply(get_aqi_level)
    
    # 天氣類型分類
    def get_weather_type(row):
        if pd.isna(row.get('precip_sum_mm', 0)) or row.get('precip_sum_mm', 0) > 0:
            return 1  # 雨天
        elif row.get('cloud_mean', 0) > 50:
            return 2  # 多雲
        elif row.get('wind_mean_kmh', 0) > 20:
            return 3  # 大風
        else:
            return 0  # 晴天
    
    data['weather_type'] = data.apply(get_weather_type, axis=1)
    
    # 污染潛勢指數
    if all(col in data.columns for col in ['wind_mean_kmh', 'calm_hours', 'rh_mean']):
        data['pollution_potential'] = (data['calm_hours'] * data['rh_mean']) / (data['wind_mean_kmh'] + 1e-8)
    
    # 6. 高級特徵工程
    print("6. 添加高級特徵工程...")
    
    # 特徵的標準化分數
    numeric_cols = ['temp_mean', 'rh_mean', 'wind_mean_kmh', 'pressure_mean_hpa']
    for col in numeric_cols:
        if col in data.columns:
            data[f'{col}_zscore'] = (data[col] - data[col].mean()) / (data[col].std() + 1e-8)
    
    # 特徵的排名
    for col in ['temp_mean', 'rh_mean', 'wind_mean_kmh']:
        if col in data.columns:
            data[f'{col}_rank'] = data[col].rank(pct=True)
    
    # 7. 時間特徵 - 只保留 year, month, day
    print("7. 添加時間特徵 - 只保留 year, month, day...")
    
    data['year'] = data['date'].dt.year
    data['month'] = data['date'].dt.month
    data['day'] = data['date'].dt.day
    
    # 保留原始日期欄位
    # data = data.drop('date', axis=1)
    
    # 處理 NaN 值
    data = data.fillna(method='bfill').fillna(method='ffill')
    
    print(f"選擇性特徵工程後特徵數量: {data.shape[1] - 1}")  # -1 for target variable
    
    return data

# 載入原始資料
print("載入原始資料...")
df_train_original = pd.read_csv('train_dataset.csv')
df_test_original = pd.read_csv('test_dataset.csv')

# 創建選擇性特徵
print("\n創建訓練資料的選擇性特徵...")
df_train_selective = create_selective_features(df_train_original, is_training=True)

print("\n創建測試資料的選擇性特徵...")
df_test_selective = create_selective_features(df_test_original, is_training=False)

# 保存選擇性特徵資料集
print("\n保存選擇性特徵資料集...")
df_train_selective.to_csv('train_dataset_selective.csv', index=False)
df_test_selective.to_csv('test_dataset_selective.csv', index=False)

print("選擇性特徵資料集已保存:")
print(f"- train_dataset_selective.csv: {df_train_selective.shape}")
print(f"- test_dataset_selective.csv: {df_test_selective.shape}")

# 比較不同版本的特徵數量
print(f"\n特徵數量比較:")
print(f"- 原始資料: {df_train_original.shape[1] - 1} 個特徵")
print(f"- 基本特徵工程: {df_train_original.shape[1] - 1 + 4} 個特徵")
print(f"- 選擇性特徵工程: {df_train_selective.shape[1] - 1} 個特徵")

# 顯示保留的特徵
print(f"\n保留的特徵類型:")
print(f"- 季節性特徵: 7 個 (sin/cos變換 + season)")
print(f"- 交互特徵: 6 個")
print(f"- 統計特徵: 4 個 (只保留變化率)")
print(f"- 領域知識特徵: 3 個")
print(f"- 高級特徵: 7 個 (zscore + rank)")
print(f"- 時間特徵: 3 個 (year, month, day)")

print("\n=== 選擇性特徵工程完成 ===")
