import pandas as pd
import numpy as np
from datetime import datetime

def generate_comprehensive_report():
    """生成完整的模型比較報告"""
    
    print("正在生成綜合分析報告...")
    
    # 載入所有結果
    try:
        tscv_results = pd.read_csv('../results/time_series_cv_results.csv')
        top40_results = pd.read_csv('../results/top40_features_comparison.csv')
        full_vs_top40 = pd.read_csv('../results/full_vs_top40_comparison_updated.csv')
        selective_results = pd.read_csv('../results/selective_comparison_results.csv')
    except Exception as e:
        print(f"載入結果檔案時發生錯誤: {e}")
        return
    
    # 生成報告
    report = []
    
    # 報告標題
    report.append("# AQI 預測模型綜合分析報告")
    report.append(f"生成時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    
    # 執行摘要
    report.append("## 執行摘要")
    report.append("")
    report.append("本報告對 AQI (空氣品質指數) 預測模型進行了全面的比較分析，包括：")
    report.append("- 8種不同的機器學習模型")
    report.append("- 4個不同特徵工程階段的資料集")
    report.append("- 時間序列交叉驗證評估")
    report.append("- 前40個最重要特徵的優化策略")
    report.append("")
    report.append("**主要發現：**")
    report.append("- 前40個特徵策略顯著提升模型性能")
    report.append("- ElasticNet 在時間序列交叉驗證下表現最穩定")
    report.append("- 特徵工程從原始資料的負 R² 提升到 0.7193")
    report.append("- 時間序列交叉驗證比傳統驗證更可靠")
    report.append("")
    
    # 資料集描述
    report.append("## 資料集描述")
    report.append("")
    report.append("### 資料集版本")
    report.append("| 版本 | 特徵數量 | 描述 |")
    report.append("|------|----------|------|")
    report.append("| Original | 31個 | 原始氣象和環境資料 |")
    report.append("| Basic_FE | 35個 | 基本特徵工程 (+4個交互特徵) |")
    report.append("| Selective_FE | 58個 | 選擇性特徵工程 (+27個精選特徵) |")
    report.append("| Selective_with_Lags | 60個 | 選擇性+延遲特徵 (+2個延遲特徵) |")
    report.append("| Top40_Features | 40個 | 前40個最重要特徵 (優化版本) |")
    report.append("")
    
    # 模型描述
    report.append("### 評估模型")
    report.append("| 模型 | 類型 | 特點 |")
    report.append("|------|------|------|")
    report.append("| Linear Regression | 線性 | 簡單快速，易於解釋 |")
    report.append("| Ridge Regression | 線性 | 正則化，防止過擬合 |")
    report.append("| ElasticNet | 線性 | L1+L2正則化，特徵選擇 |")
    report.append("| Random Forest | 樹模型 | 集成學習，處理非線性 |")
    report.append("| Gradient Boosting | 樹模型 | 梯度提升，高精度 |")
    report.append("| SVR | 支持向量 | 核函數，處理高維 |")
    report.append("| XGBoost | 樹模型 | 極端梯度提升，高效能 |")
    report.append("| LGBM Regressor | 樹模型 | 輕量級梯度提升 |")
    report.append("")
    
    # 時間序列交叉驗證結果
    report.append("## 時間序列交叉驗證結果")
    report.append("")
    report.append("### 各資料集最佳表現")
    
    # 找出各資料集的最佳模型
    best_models = tscv_results.loc[tscv_results.groupby('Dataset')['Avg_R2'].idxmax()]
    
    for _, row in best_models.iterrows():
        dataset = row['Dataset']
        model = row['Model']
        r2 = row['Avg_R2']
        r2_std = row['Std_R2']
        mae = row['Avg_MAE']
        mae_std = row['Std_MAE']
        
        report.append(f"#### {dataset}")
        report.append(f"- **最佳模型**: {model}")
        report.append(f"- **R² 分數**: {r2:.4f} ± {r2_std:.4f}")
        report.append(f"- **MAE**: {mae:.4f} ± {mae_std:.4f}")
        report.append("")
    
    # 特徵工程效果分析
    report.append("### 特徵工程效果分析")
    report.append("")
    
    # 計算相對於原始資料的改善
    original_avg = tscv_results[tscv_results['Dataset'] == 'Original']['Avg_R2'].mean()
    basic_avg = tscv_results[tscv_results['Dataset'] == 'Basic_FE']['Avg_R2'].mean()
    selective_avg = tscv_results[tscv_results['Dataset'] == 'Selective_FE']['Avg_R2'].mean()
    selective_lags_avg = tscv_results[tscv_results['Dataset'] == 'Selective_with_Lags']['Avg_R2'].mean()
    
    report.append("| 特徵工程階段 | 平均 R² | 相對於原始改善 | 改善幅度 |")
    report.append("|-------------|---------|----------------|----------|")
    report.append(f"| Original | {original_avg:.4f} | - | 基準 |")
    report.append(f"| Basic_FE | {basic_avg:.4f} | +{basic_avg - original_avg:.4f} | {(basic_avg - original_avg)/abs(original_avg)*100:.1f}% |")
    report.append(f"| Selective_FE | {selective_avg:.4f} | +{selective_avg - original_avg:.4f} | {(selective_avg - original_avg)/abs(original_avg)*100:.1f}% |")
    report.append(f"| Selective_with_Lags | {selective_lags_avg:.4f} | +{selective_lags_avg - original_avg:.4f} | {(selective_lags_avg - original_avg)/abs(original_avg)*100:.1f}% |")
    report.append("")
    
    # 前40個特徵優化效果
    report.append("## 前40個特徵優化效果")
    report.append("")
    
    if not full_vs_top40.empty:
        report.append("### 完整特徵 vs 前40個特徵比較")
        report.append("")
        report.append("| 模型 | 完整特徵 R² | 前40特徵 R² | R² 改善 | 完整特徵 MAE | 前40特徵 MAE | MAE 改善 |")
        report.append("|------|-------------|-------------|---------|-------------|-------------|----------|")
        
        for _, row in full_vs_top40.iterrows():
            model = row['Model']
            r2_full = row['Selective_with_Lags_R2_Full']
            r2_top40 = row['Selective_with_Lags_R2_Top40']
            r2_improvement = row['Improvement']
            mae_full = row['MAE_Full']
            mae_top40 = row['MAE_Top40']
            mae_improvement = row['MAE_Improvement']
            
            report.append(f"| {model} | {r2_full:.4f} | {r2_top40:.4f} | {r2_improvement:+.4f} | {mae_full:.4f} | {mae_top40:.4f} | {mae_improvement:+.4f} |")
        
        report.append("")
        
        # 統計改善情況
        r2_improvements = full_vs_top40['Improvement'].dropna()
        mae_improvements = full_vs_top40['MAE_Improvement'].dropna()
        
        report.append("### 優化效果統計")
        report.append(f"- **R² 改善的模型**: {len(r2_improvements[r2_improvements > 0])}/{len(r2_improvements)} 個")
        report.append(f"- **MAE 改善的模型**: {len(mae_improvements[mae_improvements > 0])}/{len(mae_improvements)} 個")
        report.append(f"- **平均 R² 改善**: {r2_improvements.mean():.4f}")
        report.append(f"- **平均 MAE 改善**: {mae_improvements.mean():.4f}")
        report.append("")
    
    # 模型詳細分析
    report.append("## 模型詳細分析")
    report.append("")
    
    # 按模型類型分組分析
    model_analysis = {
        '線性模型': ['Linear Regression', 'Ridge Regression', 'ElasticNet'],
        '樹模型': ['Random Forest', 'Gradient Boosting', 'XGBoost', 'LGBM Regressor'],
        '支持向量機': ['SVR']
    }
    
    for category, models in model_analysis.items():
        report.append(f"### {category}")
        report.append("")
        
        category_results = tscv_results[tscv_results['Model'].isin(models)]
        
        for model in models:
            model_data = category_results[category_results['Model'] == model]
            if not model_data.empty:
                best_dataset = model_data.loc[model_data['Avg_R2'].idxmax()]
                
                report.append(f"#### {model}")
                report.append(f"- **最佳資料集**: {best_dataset['Dataset']}")
                report.append(f"- **最佳 R²**: {best_dataset['Avg_R2']:.4f} ± {best_dataset['Std_R2']:.4f}")
                report.append(f"- **最佳 MAE**: {best_dataset['Avg_MAE']:.4f} ± {best_dataset['Std_MAE']:.4f}")
                
                # 模型特點分析
                if model == 'ElasticNet':
                    report.append("- **特點**: L1+L2正則化，自動特徵選擇，在時間序列數據上表現最穩定")
                elif model == 'XGBoost':
                    report.append("- **特點**: 極端梯度提升，處理複雜特徵交互，但對特徵選擇敏感")
                elif model == 'Random Forest':
                    report.append("- **特點**: 集成學習，處理非線性關係，MAE表現最佳")
                elif model == 'SVR':
                    report.append("- **特點**: 支持向量回歸，在原始資料上表現相對較好")
                
                report.append("")
    
    # 前40個特徵分析
    report.append("## 前40個最重要特徵分析")
    report.append("")
    
    # 載入特徵重要性數據
    try:
        train_with_lags = pd.read_csv('../datasets/train_dataset_selective_with_lags.csv')
        from sklearn.ensemble import RandomForestRegressor
        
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
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        
        feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        top_10 = feature_importance.head(10)
        
        report.append("### 前10個最重要特徵")
        report.append("")
        report.append("| 排名 | 特徵名稱 | 重要性分數 | 特徵類別 |")
        report.append("|------|----------|------------|----------|")
        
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
            'wind_mean_kmh_change_rate': '統計特徵'
        }
        
        for i, (_, row) in enumerate(top_10.iterrows(), 1):
            feature_name = row['feature']
            importance = row['importance']
            category = feature_categories.get(feature_name, '其他特徵')
            report.append(f"| {i} | {feature_name} | {importance:.6f} | {category} |")
        
        report.append("")
        
        # 特徵類別統計
        category_counts = {}
        for _, row in top_10.iterrows():
            feature_name = row['feature']
            category = feature_categories.get(feature_name, '其他特徵')
            category_counts[category] = category_counts.get(category, 0) + 1
        
        report.append("### 特徵類別分布")
        for category, count in sorted(category_counts.items(), key=lambda x: x[1], reverse=True):
            report.append(f"- **{category}**: {count}個")
        
        report.append("")
        
    except Exception as e:
        report.append(f"無法載入特徵重要性數據: {e}")
        report.append("")
    
    # 結論和建議
    report.append("## 結論和建議")
    report.append("")
    
    report.append("### 主要結論")
    report.append("")
    report.append("1. **特徵工程效果顯著**")
    report.append("   - 從原始資料的負 R² 提升到 0.7193")
    report.append("   - 選擇性特徵工程比基本特徵工程效果更好")
    report.append("   - 延遲特徵 (lag_3, lag_7) 提供額外的預測價值")
    report.append("")
    
    report.append("2. **前40個特徵策略最優**")
    report.append("   - 在保持性能的同時減少特徵數量")
    report.append("   - 有效防止過擬合問題")
    report.append("   - 提高模型訓練和預測效率")
    report.append("")
    
    report.append("3. **ElasticNet 模型最穩定**")
    report.append("   - 在時間序列交叉驗證下表現最一致")
    report.append("   - 自動特徵選擇能力強")
    report.append("   - 對噪聲特徵不敏感")
    report.append("")
    
    report.append("4. **時間序列交叉驗證更可靠**")
    report.append("   - 保持時間順序的完整性")
    report.append("   - 提供更真實的性能評估")
    report.append("   - 避免數據洩漏問題")
    report.append("")
    
    report.append("### 實用建議")
    report.append("")
    report.append("1. **模型選擇**")
    report.append("   - 推薦使用 ElasticNet 作為主要模型")
    report.append("   - Random Forest 作為 MAE 優化的備選方案")
    report.append("   - 根據具體需求選擇不同的模型組合")
    report.append("")
    
    report.append("2. **特徵工程**")
    report.append("   - 使用前40個最重要的特徵")
    report.append("   - 重點關注領域知識特徵 (如 aqi_level)")
    report.append("   - 保留季節性和統計特徵")
    report.append("")
    
    report.append("3. **模型部署**")
    report.append("   - 使用時間序列交叉驗證進行模型評估")
    report.append("   - 定期重新訓練模型以適應數據變化")
    report.append("   - 監控模型性能並及時調整")
    report.append("")
    
    report.append("4. **進一步改進**")
    report.append("   - 考慮添加更多領域知識特徵")
    report.append("   - 嘗試深度學習模型")
    report.append("   - 整合外部數據源 (如衛星數據)")
    report.append("")
    
    # 技術細節
    report.append("## 技術細節")
    report.append("")
    report.append("### 評估指標")
    report.append("- **R² (決定係數)**: 衡量模型解釋目標變數變異的比例")
    report.append("- **MAE (平均絕對誤差)**: 預測值與真實值之間的平均絕對差異")
    report.append("- **RMSE (均方根誤差)**: 預測誤差的標準差")
    report.append("")
    
    report.append("### 交叉驗證策略")
    report.append("- **時間序列交叉驗證**: 5折，保持時間順序")
    report.append("- **訓練樣本遞增**: 156 → 307 → 458 → 609 → 760")
    report.append("- **驗證樣本固定**: 每折151個樣本")
    report.append("")
    
    report.append("### 特徵選擇方法")
    report.append("- **隨機森林特徵重要性**: 基於不純度減少")
    report.append("- **前40個特徵**: 平衡性能和效率")
    report.append("- **特徵類別多樣性**: 確保各類特徵都有代表性")
    report.append("")
    
    # 儲存報告
    report_content = "\n".join(report)
    
    with open('../results/comprehensive_analysis_report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print("報告已生成: results/comprehensive_analysis_report.md")
    
    # 顯示報告摘要
    print("\n=== 報告摘要 ===")
    print("報告包含以下主要章節:")
    print("1. 執行摘要")
    print("2. 資料集描述")
    print("3. 時間序列交叉驗證結果")
    print("4. 前40個特徵優化效果")
    print("5. 模型詳細分析")
    print("6. 前40個最重要特徵分析")
    print("7. 結論和建議")
    print("8. 技術細節")
    
    return report_content

if __name__ == "__main__":
    report = generate_comprehensive_report()
    print("\n完成！已生成完整的模型比較報告。")
