import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, KFold
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

def cross_validation_analysis():
    """使用交叉驗證分析模型穩定性"""
    
    print("=== 交叉驗證分析 ===\n")
    
    # 載入資料
    train_with_lags = pd.read_csv('../datasets/train_dataset_selective_with_lags.csv')
    train_selective = pd.read_csv('../datasets/train_dataset_selective.csv')
    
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
    
    X_with_lags, y_with_lags = prepare_data(train_with_lags.copy())
    X_selective, y_selective = prepare_data(train_selective.copy())
    
    # 標準化
    scaler_lags = StandardScaler()
    scaler_selective = StandardScaler()
    
    X_with_lags_scaled = scaler_lags.fit_transform(X_with_lags)
    X_selective_scaled = scaler_selective.fit_transform(X_selective)
    
    # 定義交叉驗證
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # 定義模型
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge (α=1.0)': Ridge(alpha=1.0),
        'Ridge (α=10.0)': Ridge(alpha=10.0),
        'ElasticNet (α=0.1)': ElasticNet(alpha=0.1, l1_ratio=0.5),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42)
    }
    
    print("選擇性特徵工程 (57個特徵):")
    print("-" * 50)
    
    for model_name, model in models.items():
        scores = cross_val_score(model, X_selective_scaled, y_selective, 
                               cv=cv, scoring='r2')
        mean_score = scores.mean()
        std_score = scores.std()
        
        print(f"{model_name:20s}: R2 = {mean_score:.4f} ± {std_score:.4f}")
    
    print("\n選擇性+延遲特徵 (59個特徵):")
    print("-" * 50)
    
    for model_name, model in models.items():
        scores = cross_val_score(model, X_with_lags_scaled, y_with_lags, 
                               cv=cv, scoring='r2')
        mean_score = scores.mean()
        std_score = scores.std()
        
        print(f"{model_name:20s}: R2 = {mean_score:.4f} ± {std_score:.4f}")
    
    # 比較改善
    print("\n改善比較 (延遲特徵 vs 選擇性特徵):")
    print("-" * 50)
    
    for model_name, model in models.items():
        scores_selective = cross_val_score(model, X_selective_scaled, y_selective, 
                                         cv=cv, scoring='r2')
        scores_with_lags = cross_val_score(model, X_with_lags_scaled, y_with_lags, 
                                         cv=cv, scoring='r2')
        
        improvement = scores_with_lags.mean() - scores_selective.mean()
        std_improvement = np.sqrt(scores_with_lags.var() + scores_selective.var())
        
        print(f"{model_name:20s}: 改善 = {improvement:+.4f} ± {std_improvement:.4f}")

def bootstrap_analysis():
    """使用 Bootstrap 分析模型穩定性"""
    
    print("\n=== Bootstrap 分析 ===")
    
    # 載入資料
    train_with_lags = pd.read_csv('../datasets/train_dataset_selective_with_lags.csv')
    train_selective = pd.read_csv('../datasets/train_dataset_selective.csv')
    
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
    
    X_with_lags, y_with_lags = prepare_data(train_with_lags.copy())
    X_selective, y_selective = prepare_data(train_selective.copy())
    
    # Bootstrap 參數
    n_bootstrap = 100
    bootstrap_size = 0.8
    
    def bootstrap_scores(X, y, model, n_bootstrap=100):
        scores = []
        n_samples = len(X)
        bootstrap_size_int = int(n_samples * bootstrap_size)
        
        for i in range(n_bootstrap):
            # 隨機採樣
            indices = np.random.choice(n_samples, bootstrap_size_int, replace=True)
            X_boot = X[indices]
            y_boot = y.iloc[indices]
            
            # 訓練模型
            model.fit(X_boot, y_boot)
            
            # 在整個資料集上評估
            y_pred = model.predict(X)
            score = r2_score(y, y_pred)
            scores.append(score)
        
        return np.array(scores)
    
    # 標準化
    scaler_lags = StandardScaler()
    scaler_selective = StandardScaler()
    
    X_with_lags_scaled = scaler_lags.fit_transform(X_with_lags)
    X_selective_scaled = scaler_selective.fit_transform(X_selective)
    
    # 測試線性回歸
    print("線性回歸 Bootstrap 分析:")
    print("-" * 30)
    
    lr = LinearRegression()
    
    scores_selective = bootstrap_scores(X_selective_scaled, y_selective, lr, n_bootstrap)
    scores_with_lags = bootstrap_scores(X_with_lags_scaled, y_with_lags, lr, n_bootstrap)
    
    print(f"選擇性特徵工程: R2 = {scores_selective.mean():.4f} ± {scores_selective.std():.4f}")
    print(f"選擇性+延遲特徵: R2 = {scores_with_lags.mean():.4f} ± {scores_with_lags.std():.4f}")
    print(f"改善: {scores_with_lags.mean() - scores_selective.mean():+.4f}")
    
    # 統計檢驗
    from scipy import stats
    t_stat, p_value = stats.ttest_rel(scores_with_lags, scores_selective)
    print(f"配對 t 檢驗: t = {t_stat:.4f}, p = {p_value:.4f}")
    
    if p_value < 0.05:
        print("改善在統計上顯著 (p < 0.05)")
    else:
        print("改善在統計上不顯著 (p >= 0.05)")

if __name__ == "__main__":
    # 交叉驗證分析
    cross_validation_analysis()
    
    # Bootstrap 分析
    bootstrap_analysis()
    
    print("\n完成！已進行交叉驗證和 Bootstrap 分析。")
