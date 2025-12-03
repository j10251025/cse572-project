import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

print("=== 測試資料集多種機器學習模型比較：有無特徵工程的影響 ===\n")

# 1. 載入測試資料集
print("1. 載入測試資料集...")
df_test_with_features = pd.read_csv('test_dataset_clean.csv')  # 有特徵工程
df_test_without_features = pd.read_csv('test_dataset.csv')     # 無特徵工程

print(f"有特徵工程測試資料集: {df_test_with_features.shape}")
print(f"無特徵工程測試資料集: {df_test_without_features.shape}")

# 2. 準備測試資料
print("\n2. 準備測試資料...")

def prepare_test_data(df, dataset_name):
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

# 準備兩個測試資料集
X_test_with_features, y_test_with_features = prepare_test_data(df_test_with_features, "有特徵工程測試")
X_test_without_features, y_test_without_features = prepare_test_data(df_test_without_features, "無特徵工程測試")

# 3. 載入訓練資料集用於模型訓練
print("\n3. 載入訓練資料集用於模型訓練...")
df_train_with_features = pd.read_csv('train_dataset_clean.csv')
df_train_without_features = pd.read_csv('train_dataset.csv')

def prepare_train_data(df, dataset_name):
    data = df.copy()
    data['date'] = pd.to_datetime(data['date'])
    data['year'] = data['date'].dt.year
    data['month'] = data['date'].dt.month
    data['day'] = data['date'].dt.day
    data['dayofweek'] = data['date'].dt.dayofweek
    data['dayofyear'] = data['date'].dt.dayofyear
    data = data.drop('date', axis=1)
    X = data.drop('pm25', axis=1)
    y = data['pm25']
    return X, y

X_train_with_features, y_train_with_features = prepare_train_data(df_train_with_features, "有特徵工程訓練")
X_train_without_features, y_train_without_features = prepare_train_data(df_train_without_features, "無特徵工程訓練")

print(f"有特徵工程訓練資料集: {X_train_with_features.shape}")
print(f"無特徵工程訓練資料集: {X_train_without_features.shape}")

# 4. 定義所有模型
print("\n4. 定義所有模型...")

models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(random_state=42),
    'SVR': SVR(kernel='rbf', C=1.0, gamma='scale'),
    'Ridge Regression': Ridge(alpha=1.0, random_state=42),
    'XGBoost': xgb.XGBRegressor(random_state=42, n_jobs=-1),
    'ElasticNet': ElasticNet(alpha=1.0, random_state=42),
    'LGBM Regressor': lgb.LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1)
}

print(f"將訓練 {len(models)} 種模型")

# 5. 訓練和評估函數
def train_and_evaluate_models(X_train, X_test, y_train, y_test, dataset_name):
    results = {}
    
    print(f"\n5. 訓練 {dataset_name} 模型...")
    
    for name, model in models.items():
        print(f"  訓練 {name}...")
        
        # 對於需要標準化的模型
        if name in ['SVR', 'Ridge Regression', 'ElasticNet']:
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        
        # 計算評估指標
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'r2': r2,
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'predictions': y_pred
        }
    
    return results

# 6. 訓練所有模型
results_with_features = train_and_evaluate_models(
    X_train_with_features, X_test_with_features, y_train_with_features, y_test_with_features, "有特徵工程"
)

results_without_features = train_and_evaluate_models(
    X_train_without_features, X_test_without_features, y_train_without_features, y_test_without_features, "無特徵工程"
)

# 7. 顯示結果
print("\n" + "="*80)
print("6. 測試資料集模型比較結果")
print("="*80)

# 創建比較表格
comparison_data = []
for model_name in models.keys():
    with_r2 = results_with_features[model_name]['r2']
    without_r2 = results_without_features[model_name]['r2']
    r2_improvement = with_r2 - without_r2
    
    with_mse = results_with_features[model_name]['mse']
    without_mse = results_without_features[model_name]['mse']
    mse_improvement = without_mse - with_mse  # MSE越小越好
    
    with_rmse = results_with_features[model_name]['rmse']
    without_rmse = results_without_features[model_name]['rmse']
    rmse_improvement = without_rmse - with_rmse  # RMSE越小越好
    
    with_mae = results_with_features[model_name]['mae']
    without_mae = results_without_features[model_name]['mae']
    mae_improvement = without_mae - with_mae  # MAE越小越好
    
    comparison_data.append({
        'Model': model_name,
        'R2_With': with_r2,
        'R2_Without': without_r2,
        'R2_Improvement': r2_improvement,
        'MSE_With': with_mse,
        'MSE_Without': without_mse,
        'MSE_Improvement': mse_improvement,
        'RMSE_With': with_rmse,
        'RMSE_Without': without_rmse,
        'RMSE_Improvement': rmse_improvement,
        'MAE_With': with_mae,
        'MAE_Without': without_mae,
        'MAE_Improvement': mae_improvement
    })

# 轉換為DataFrame並排序
comparison_df = pd.DataFrame(comparison_data)
comparison_df = comparison_df.sort_values('R2_Improvement', ascending=False)

print("\n詳細比較結果:")
print("-" * 80)
print(f"{'Model':<20} {'R2_With':<8} {'R2_Without':<10} {'R2_Improve':<10} {'MSE_Improve':<12} {'RMSE_Improve':<12} {'MAE_Improve':<10}")
print("-" * 80)

for _, row in comparison_df.iterrows():
    print(f"{row['Model']:<20} {row['R2_With']:<8.4f} {row['R2_Without']:<10.4f} {row['R2_Improvement']:<10.4f} {row['MSE_Improvement']:<12.4f} {row['RMSE_Improvement']:<12.4f} {row['MAE_Improvement']:<10.4f}")

# 8. 統計摘要
print("\n" + "="*80)
print("7. 測試資料集統計摘要")
print("="*80)

# 計算平均改善
avg_r2_improvement = comparison_df['R2_Improvement'].mean()
avg_mse_improvement = comparison_df['MSE_Improvement'].mean()
avg_rmse_improvement = comparison_df['RMSE_Improvement'].mean()
avg_mae_improvement = comparison_df['MAE_Improvement'].mean()

print(f"平均 R2 改善: {avg_r2_improvement:.4f}")
print(f"平均 MSE 改善: {avg_mse_improvement:.4f}")
print(f"平均 RMSE 改善: {avg_rmse_improvement:.4f}")
print(f"平均 MAE 改善: {avg_mae_improvement:.4f}")

# 計算改善的模型數量
models_improved_r2 = len(comparison_df[comparison_df['R2_Improvement'] > 0])
models_improved_mse = len(comparison_df[comparison_df['MSE_Improvement'] > 0])
models_improved_rmse = len(comparison_df[comparison_df['RMSE_Improvement'] > 0])
models_improved_mae = len(comparison_df[comparison_df['MAE_Improvement'] > 0])

print(f"\n改善的模型數量:")
print(f"R2 改善: {models_improved_r2}/{len(models)} 個模型")
print(f"MSE 改善: {models_improved_mse}/{len(models)} 個模型")
print(f"RMSE 改善: {models_improved_rmse}/{len(models)} 個模型")
print(f"MAE 改善: {models_improved_mae}/{len(models)} 個模型")

# 9. 最佳模型分析
print("\n" + "="*80)
print("8. 測試資料集最佳模型分析")
print("="*80)

best_model_with = comparison_df.iloc[0]
print(f"最佳改善模型: {best_model_with['Model']}")
print(f"R2 改善: {best_model_with['R2_Improvement']:.4f}")
print(f"MSE 改善: {best_model_with['MSE_Improvement']:.4f}")

# 10. 結論
print("\n" + "="*80)
print("9. 測試資料集結論")
print("="*80)

if avg_r2_improvement > 0:
    print(f"[成功] 特徵工程對測試資料集的大多數模型有正面影響！")
    print(f"平均 R2 提升了 {avg_r2_improvement:.4f}")
    print(f"平均 MSE 降低了 {avg_mse_improvement:.4f}")
    print(f"平均 RMSE 降低了 {avg_rmse_improvement:.4f}")
    print(f"平均 MAE 降低了 {avg_mae_improvement:.4f}")
    print(f"有 {models_improved_r2}/{len(models)} 個模型的 R2 得到改善")
else:
    print(f"[失敗] 特徵工程沒有顯著改善測試資料集模型表現")
    print(f"平均 R2 變化: {avg_r2_improvement:.4f}")

print(f"\n特徵工程新增的特徵數量: {X_test_with_features.shape[1] - X_test_without_features.shape[1]}")
print(f"總特徵數量: {X_test_with_features.shape[1]} vs {X_test_without_features.shape[1]}")
print(f"測試樣本數量: {X_test_with_features.shape[0]}")

# 11. 保存結果
print("\n" + "="*80)
print("10. 保存測試結果")
print("="*80)

comparison_df.to_csv('test_model_comparison_results.csv', index=False)
print("測試資料集比較結果已保存到 test_model_comparison_results.csv")

# 12. 與訓練資料集結果比較
print("\n" + "="*80)
print("11. 與訓練資料集結果比較")
print("="*80)

print("測試資料集 vs 訓練資料集改善比較:")
print(f"測試資料集平均 R2 改善: {avg_r2_improvement:.4f}")
print(f"測試資料集改善模型數: {models_improved_r2}/{len(models)}")

# 讀取訓練資料集結果進行比較
try:
    train_results = pd.read_csv('model_comparison_results.csv')
    train_avg_r2 = train_results['R2_Improvement'].mean()
    train_improved_count = len(train_results[train_results['R2_Improvement'] > 0])
    
    print(f"訓練資料集平均 R2 改善: {train_avg_r2:.4f}")
    print(f"訓練資料集改善模型數: {train_improved_count}/{len(models)}")
    
    print(f"\n測試資料集相對於訓練資料集的表現:")
    print(f"R2 改善差異: {avg_r2_improvement - train_avg_r2:.4f}")
    print(f"改善模型數差異: {models_improved_r2 - train_improved_count}")
    
except FileNotFoundError:
    print("未找到訓練資料集結果檔案，無法進行比較")
