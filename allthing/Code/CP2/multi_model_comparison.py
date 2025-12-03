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

print("=== 多種機器學習模型比較：有無特徵工程的影響 ===\n")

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

# 4. 定義所有模型
print("\n4. 定義所有模型...")

models = {
    'Linear Regression': LinearRegression(),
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
    X_train_with, X_test_with, y_train_with, y_test_with, "有特徵工程"
)

results_without_features = train_and_evaluate_models(
    X_train_without, X_test_without, y_train_without, y_test_without, "無特徵工程"
)

# 7. 顯示結果
print("\n" + "="*80)
print("6. 模型比較結果")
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
print("7. 統計摘要")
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
print("8. 最佳模型分析")
print("="*80)

best_model_with = comparison_df.iloc[0]
print(f"最佳改善模型: {best_model_with['Model']}")
print(f"R2 改善: {best_model_with['R2_Improvement']:.4f}")
print(f"MSE 改善: {best_model_with['MSE_Improvement']:.4f}")

# 10. 結論
print("\n" + "="*80)
print("9. 結論")
print("="*80)

if avg_r2_improvement > 0:
    print(f"[成功] 特徵工程對大多數模型有正面影響！")
    print(f"平均 R2 提升了 {avg_r2_improvement:.4f}")
    print(f"平均 MSE 降低了 {avg_mse_improvement:.4f}")
    print(f"平均 RMSE 降低了 {avg_rmse_improvement:.4f}")
    print(f"平均 MAE 降低了 {avg_mae_improvement:.4f}")
    print(f"有 {models_improved_r2}/{len(models)} 個模型的 R2 得到改善")
else:
    print(f"[失敗] 特徵工程沒有顯著改善模型表現")
    print(f"平均 R2 變化: {avg_r2_improvement:.4f}")

print(f"\n特徵工程新增的特徵數量: {X_with_features.shape[1] - X_without_features.shape[1]}")
print(f"總特徵數量: {X_with_features.shape[1]} vs {X_without_features.shape[1]}")

# 11. 保存結果
print("\n" + "="*80)
print("10. 保存結果")
print("="*80)

comparison_df.to_csv('model_comparison_results.csv', index=False)
print("比較結果已保存到 model_comparison_results.csv")
