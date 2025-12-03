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

print("=== 測試選擇性特徵工程的效果 ===\n")

def prepare_data(df, has_date=True):
    """準備資料"""
    data = df.copy()
    if has_date and 'date' in data.columns:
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

def train_and_evaluate_models(X_train, X_test, y_train, y_test, dataset_name):
    """訓練和評估模型"""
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
    
    results = {}
    
    for name, model in models.items():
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
            'mae': mae
        }
    
    return results

# 載入四個版本的資料
print("1. 載入四個版本的資料...")

# 原始資料 (無特徵工程)
df_original = pd.read_csv('train_dataset.csv')
X_original, y_original = prepare_data(df_original, has_date=True)

# 基本特徵工程
df_basic_fe = pd.read_csv('train_dataset_clean.csv')
X_basic_fe, y_basic_fe = prepare_data(df_basic_fe, has_date=True)

# 選擇性特徵工程
df_selective = pd.read_csv('train_dataset_selective.csv')
X_selective, y_selective = prepare_data(df_selective, has_date=True)

# 增強特徵工程
df_enhanced = pd.read_csv('train_dataset_enhanced_with_date.csv')
X_enhanced, y_enhanced = prepare_data(df_enhanced, has_date=True)

print(f"原始資料: {X_original.shape[1]} 個特徵")
print(f"基本特徵工程: {X_basic_fe.shape[1]} 個特徵")
print(f"選擇性特徵工程: {X_selective.shape[1]} 個特徵")
print(f"增強特徵工程: {X_enhanced.shape[1]} 個特徵")

# 分割資料
print("\n2. 分割資料...")
X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(
    X_original, y_original, test_size=0.2, random_state=42
)
X_train_basic, X_test_basic, y_train_basic, y_test_basic = train_test_split(
    X_basic_fe, y_basic_fe, test_size=0.2, random_state=42
)
X_train_sel, X_test_sel, y_train_sel, y_test_sel = train_test_split(
    X_selective, y_selective, test_size=0.2, random_state=42
)
X_train_enh, X_test_enh, y_train_enh, y_test_enh = train_test_split(
    X_enhanced, y_enhanced, test_size=0.2, random_state=42
)

# 訓練和評估模型
print("\n3. 訓練和評估模型...")

print("訓練原始資料模型...")
results_original = train_and_evaluate_models(X_train_orig, X_test_orig, y_train_orig, y_test_orig, "原始資料")

print("訓練基本特徵工程模型...")
results_basic = train_and_evaluate_models(X_train_basic, X_test_basic, y_train_basic, y_test_basic, "基本特徵工程")

print("訓練選擇性特徵工程模型...")
results_selective = train_and_evaluate_models(X_train_sel, X_test_sel, y_train_sel, y_test_sel, "選擇性特徵工程")

print("訓練增強特徵工程模型...")
results_enhanced = train_and_evaluate_models(X_train_enh, X_test_enh, y_train_enh, y_test_enh, "增強特徵工程")

# 比較結果
print("\n" + "="*120)
print("4. 四版本比較結果")
print("="*120)

# 創建比較表格
comparison_data = []
for model_name in results_original.keys():
    orig_r2 = results_original[model_name]['r2']
    basic_r2 = results_basic[model_name]['r2']
    selective_r2 = results_selective[model_name]['r2']
    enhanced_r2 = results_enhanced[model_name]['r2']
    
    basic_improvement = basic_r2 - orig_r2
    selective_improvement = selective_r2 - orig_r2
    enhanced_improvement = enhanced_r2 - orig_r2
    selective_vs_basic = selective_r2 - basic_r2
    enhanced_vs_selective = enhanced_r2 - selective_r2
    
    comparison_data.append({
        'Model': model_name,
        'Original_R2': orig_r2,
        'Basic_FE_R2': basic_r2,
        'Selective_FE_R2': selective_r2,
        'Enhanced_FE_R2': enhanced_r2,
        'Basic_Improvement': basic_improvement,
        'Selective_Improvement': selective_improvement,
        'Enhanced_Improvement': enhanced_improvement,
        'Selective_vs_Basic': selective_vs_basic,
        'Enhanced_vs_Selective': enhanced_vs_selective
    })

comparison_df = pd.DataFrame(comparison_data)
comparison_df = comparison_df.sort_values('Selective_Improvement', ascending=False)

print("\n詳細比較結果:")
print("-" * 120)
print(f"{'Model':<20} {'Original':<10} {'Basic_FE':<10} {'Selective_FE':<12} {'Enhanced_FE':<12} {'Sel_vs_Basic':<12} {'Enh_vs_Sel':<12}")
print("-" * 120)

for _, row in comparison_df.iterrows():
    print(f"{row['Model']:<20} {row['Original_R2']:<10.4f} {row['Basic_FE_R2']:<10.4f} {row['Selective_FE_R2']:<12.4f} {row['Enhanced_FE_R2']:<12.4f} {row['Selective_vs_Basic']:<12.4f} {row['Enhanced_vs_Selective']:<12.4f}")

# 統計摘要
print("\n" + "="*120)
print("5. 統計摘要")
print("="*120)

# 計算平均改善
avg_basic_improvement = comparison_df['Basic_Improvement'].mean()
avg_selective_improvement = comparison_df['Selective_Improvement'].mean()
avg_enhanced_improvement = comparison_df['Enhanced_Improvement'].mean()
avg_selective_vs_basic = comparison_df['Selective_vs_Basic'].mean()
avg_enhanced_vs_selective = comparison_df['Enhanced_vs_Selective'].mean()

print(f"平均 R2 改善:")
print(f"  基本特徵工程: {avg_basic_improvement:.4f}")
print(f"  選擇性特徵工程: {avg_selective_improvement:.4f}")
print(f"  增強特徵工程: {avg_enhanced_improvement:.4f}")
print(f"  選擇性 vs 基本: {avg_selective_vs_basic:.4f}")
print(f"  增強 vs 選擇性: {avg_enhanced_vs_selective:.4f}")

# 計算改善的模型數量
models_improved_basic = len(comparison_df[comparison_df['Basic_Improvement'] > 0])
models_improved_selective = len(comparison_df[comparison_df['Selective_Improvement'] > 0])
models_improved_enhanced = len(comparison_df[comparison_df['Enhanced_Improvement'] > 0])
models_selective_better = len(comparison_df[comparison_df['Selective_vs_Basic'] > 0])
models_enhanced_better = len(comparison_df[comparison_df['Enhanced_vs_Selective'] > 0])

print(f"\n改善的模型數量:")
print(f"  基本特徵工程改善: {models_improved_basic}/{len(comparison_df)} 個模型")
print(f"  選擇性特徵工程改善: {models_improved_selective}/{len(comparison_df)} 個模型")
print(f"  增強特徵工程改善: {models_improved_enhanced}/{len(comparison_df)} 個模型")
print(f"  選擇性優於基本: {models_selective_better}/{len(comparison_df)} 個模型")
print(f"  增強優於選擇性: {models_enhanced_better}/{len(comparison_df)} 個模型")

# 特徵效率分析
print("\n" + "="*120)
print("6. 特徵效率分析")
print("="*120)

print(f"特徵數量比較:")
print(f"  原始: {X_original.shape[1]} 個特徵")
print(f"  基本: {X_basic_fe.shape[1]} 個特徵 (+{X_basic_fe.shape[1] - X_original.shape[1]})")
print(f"  選擇性: {X_selective.shape[1]} 個特徵 (+{X_selective.shape[1] - X_original.shape[1]})")
print(f"  增強: {X_enhanced.shape[1]} 個特徵 (+{X_enhanced.shape[1] - X_original.shape[1]})")

print(f"\n特徵效率 (R2改善/新增特徵數):")
print(f"  基本特徵工程: {avg_basic_improvement/(X_basic_fe.shape[1] - X_original.shape[1]):.6f}")
print(f"  選擇性特徵工程: {avg_selective_improvement/(X_selective.shape[1] - X_original.shape[1]):.6f}")
print(f"  增強特徵工程: {avg_enhanced_improvement/(X_enhanced.shape[1] - X_original.shape[1]):.6f}")

# 保存結果
print("\n" + "="*120)
print("7. 保存結果")
print("="*120)

comparison_df.to_csv('selective_comparison_results.csv', index=False)
print("比較結果已保存到 selective_comparison_results.csv")

print("\n=== 選擇性特徵工程測試完成 ===")
print(f"選擇性特徵工程在 {models_selective_better}/{len(comparison_df)} 個模型中優於基本特徵工程")
print(f"增強特徵工程在 {models_enhanced_better}/{len(comparison_df)} 個模型中優於選擇性特徵工程")
print(f"選擇性特徵工程平均 R2 改善: {avg_selective_improvement:.4f}")
print(f"增強特徵工程平均 R2 改善: {avg_enhanced_improvement:.4f}")
