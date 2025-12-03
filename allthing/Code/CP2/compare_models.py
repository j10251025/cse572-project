import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

print("=== 比較特徵工程對隨機森林模型表現的影響 ===\n")

# 1. 載入兩個資料集
print("1. 載入資料集...")
df_with_features = pd.read_csv('train_dataset_clean.csv')  # 有特徵工程
df_without_features = pd.read_csv('train_dataset.csv')     # 無特徵工程

print(f"有特徵工程資料集: {df_with_features.shape}")
print(f"無特徵工程資料集: {df_without_features.shape}")

# 2. 準備資料
print("\n2. 準備資料...")

def prepare_data(df, dataset_name):
    # 複製資料避免修改原始資料
    data = df.copy()
    
    # 處理日期特徵
    data['date'] = pd.to_datetime(data['date'])
    data['year'] = data['date'].dt.year
    data['month'] = data['date'].dt.month
    data['day'] = data['date'].dt.day
    data['dayofweek'] = data['date'].dt.dayofweek
    data['dayofyear'] = data['date'].dt.dayofyear
    
    # 移除原始日期欄位
    data = data.drop('date', axis=1)
    
    # 分割特徵和目標變數
    X = data.drop('pm25', axis=1)
    y = data['pm25']
    
    print(f"{dataset_name} - 特徵數量: {X.shape[1]}")
    print(f"{dataset_name} - 樣本數量: {X.shape[0]}")
    
    return X, y

# 準備兩個資料集
X_with_features, y_with_features = prepare_data(df_with_features, "有特徵工程")
X_without_features, y_without_features = prepare_data(df_without_features, "無特徵工程")

# 3. 分割訓練和測試集
print("\n3. 分割訓練和測試集...")
X_train_with, X_test_with, y_train_with, y_test_with = train_test_split(
    X_with_features, y_with_features, test_size=0.2, random_state=42
)

X_train_without, X_test_without, y_train_without, y_test_without = train_test_split(
    X_without_features, y_without_features, test_size=0.2, random_state=42
)

print(f"有特徵工程 - 訓練集: {X_train_with.shape}, 測試集: {X_test_with.shape}")
print(f"無特徵工程 - 訓練集: {X_train_without.shape}, 測試集: {X_test_without.shape}")

# 4. 訓練隨機森林模型
print("\n4. 訓練隨機森林模型...")

# 有特徵工程的模型
rf_with_features = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
rf_with_features.fit(X_train_with, y_train_with)

# 無特徵工程的模型
rf_without_features = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
rf_without_features.fit(X_train_without, y_train_without)

print("模型訓練完成！")

# 5. 預測和評估
print("\n5. 模型評估...")

def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n{model_name} 模型表現:")
    print(f"  R2 Score: {r2:.4f}")
    print(f"  MSE: {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE: {mae:.4f}")
    
    return {
        'r2': r2,
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'predictions': y_pred
    }

# 評估兩個模型
results_with = evaluate_model(rf_with_features, X_test_with, y_test_with, "有特徵工程")
results_without = evaluate_model(rf_without_features, X_test_without, y_test_without, "無特徵工程")

# 6. 比較結果
print("\n" + "="*60)
print("6. 模型比較結果")
print("="*60)

print(f"\n{'指標':<10} {'有特徵工程':<15} {'無特徵工程':<15} {'改善幅度':<15}")
print("-" * 60)

r2_improvement = results_with['r2'] - results_without['r2']
mse_improvement = results_without['mse'] - results_with['mse']  # MSE越小越好
rmse_improvement = results_without['rmse'] - results_with['rmse']  # RMSE越小越好
mae_improvement = results_without['mae'] - results_with['mae']  # MAE越小越好

print(f"{'R2':<10} {results_with['r2']:<15.4f} {results_without['r2']:<15.4f} {r2_improvement:+.4f}")
print(f"{'MSE':<10} {results_with['mse']:<15.4f} {results_without['mse']:<15.4f} {mse_improvement:+.4f}")
print(f"{'RMSE':<10} {results_with['rmse']:<15.4f} {results_without['rmse']:<15.4f} {rmse_improvement:+.4f}")
print(f"{'MAE':<10} {results_with['mae']:<15.4f} {results_without['mae']:<15.4f} {mae_improvement:+.4f}")

# 7. 特徵重要性分析
print("\n" + "="*60)
print("7. 特徵重要性分析 (有特徵工程模型)")
print("="*60)

feature_importance = pd.DataFrame({
    'feature': X_with_features.columns,
    'importance': rf_with_features.feature_importances_
}).sort_values('importance', ascending=False)

print("\n前10個最重要的特徵:")
for i, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
    print(f"{i:2d}. {row['feature']:<30} {row['importance']:.4f}")

# 8. 結論
print("\n" + "="*60)
print("8. 結論")
print("="*60)

if r2_improvement > 0:
    print(f"[成功] 特徵工程確實有正面影響！")
    print(f"   R2 提升了 {r2_improvement:.4f}")
    print(f"   MSE 降低了 {mse_improvement:.4f}")
    print(f"   RMSE 降低了 {rmse_improvement:.4f}")
    print(f"   MAE 降低了 {mae_improvement:.4f}")
else:
    print(f"[失敗] 特徵工程沒有顯著改善模型表現")
    print(f"   R2 變化: {r2_improvement:.4f}")

print(f"\n特徵工程新增的特徵數量: {X_with_features.shape[1] - X_without_features.shape[1]}")
print(f"總特徵數量增加: {X_with_features.shape[1]} vs {X_without_features.shape[1]}")
