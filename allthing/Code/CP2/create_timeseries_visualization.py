import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches

def create_timeseries_cv_visualization():
    """創建時間序列交叉驗證的視覺化圖表"""
    
    # 設置中文字體
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 創建圖表
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # 數據準備
    total_samples = 911
    n_splits = 5
    samples_per_fold = 151
    
    # 傳統交叉驗證 (隨機分割)
    ax1.set_title('傳統交叉驗證 (隨機分割) - 存在數據洩漏問題', fontsize=14, fontweight='bold')
    ax1.set_xlim(0, total_samples)
    ax1.set_ylim(0, 1)
    ax1.set_xlabel('樣本索引 (時間順序)', fontsize=12)
    ax1.set_ylabel('折數', fontsize=12)
    
    # 隨機分割示例
    np.random.seed(42)
    for fold in range(n_splits):
        # 隨機選擇驗證集
        val_start = np.random.randint(0, total_samples - samples_per_fold)
        val_end = val_start + samples_per_fold
        
        # 訓練集是剩餘部分
        train_indices = list(range(0, val_start)) + list(range(val_end, total_samples))
        
        # 繪製訓練集
        for i in train_indices:
            ax1.add_patch(Rectangle((i, fold * 0.15), 1, 0.1, 
                                  facecolor='lightblue', edgecolor='blue', alpha=0.7))
        
        # 繪製驗證集
        ax1.add_patch(Rectangle((val_start, fold * 0.15), samples_per_fold, 0.1, 
                               facecolor='red', edgecolor='darkred', alpha=0.7))
        
        # 添加標籤
        ax1.text(val_start + samples_per_fold/2, fold * 0.15 + 0.05, 
                f'Fold {fold+1}', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # 添加問題標註
    ax1.annotate('問題：未來數據可能用於預測過去', 
                xy=(total_samples * 0.7, 0.4), xytext=(total_samples * 0.5, 0.6),
                arrowprops=dict(arrowstyle='->', color='red', lw=2),
                fontsize=12, color='red', fontweight='bold')
    
    ax1.set_yticks([i * 0.15 + 0.05 for i in range(n_splits)])
    ax1.set_yticklabels([f'Fold {i+1}' for i in range(n_splits)])
    ax1.grid(True, alpha=0.3)
    
    # 時間序列交叉驗證
    ax2.set_title('時間序列交叉驗證 - 保持時間順序，避免數據洩漏', fontsize=14, fontweight='bold')
    ax2.set_xlim(0, total_samples)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel('樣本索引 (時間順序)', fontsize=12)
    ax2.set_ylabel('折數', fontsize=12)
    
    # 時間序列分割
    for fold in range(n_splits):
        # 訓練集：從開始到當前位置
        train_end = (fold + 1) * samples_per_fold
        val_start = train_end
        val_end = val_start + samples_per_fold
        
        # 繪製訓練集 (過去)
        ax2.add_patch(Rectangle((0, fold * 0.15), train_end, 0.1, 
                               facecolor='lightgreen', edgecolor='green', alpha=0.7))
        
        # 繪製驗證集 (未來)
        ax2.add_patch(Rectangle((val_start, fold * 0.15), samples_per_fold, 0.1, 
                               facecolor='orange', edgecolor='darkorange', alpha=0.7))
        
        # 添加標籤
        ax2.text(val_start + samples_per_fold/2, fold * 0.15 + 0.05, 
                f'Fold {fold+1}', ha='center', va='center', fontsize=10, fontweight='bold')
        
        # 添加時間箭頭
        ax2.arrow(train_end - 20, fold * 0.15 + 0.05, 15, 0, 
                 head_width=0.02, head_length=5, fc='black', ec='black')
    
    # 添加優勢標註
    ax2.annotate('優勢：嚴格保持時間順序\n訓練集永遠在驗證集之前', 
                xy=(total_samples * 0.7, 0.4), xytext=(total_samples * 0.5, 0.6),
                arrowprops=dict(arrowstyle='->', color='green', lw=2),
                fontsize=12, color='green', fontweight='bold')
    
    ax2.set_yticks([i * 0.15 + 0.05 for i in range(n_splits)])
    ax2.set_yticklabels([f'Fold {i+1}' for i in range(n_splits)])
    ax2.grid(True, alpha=0.3)
    
    # 添加圖例
    legend_elements = [
        mpatches.Patch(color='lightblue', label='訓練集 (傳統CV)'),
        mpatches.Patch(color='red', label='驗證集 (傳統CV)'),
        mpatches.Patch(color='lightgreen', label='訓練集 (時間序列CV)'),
        mpatches.Patch(color='orange', label='驗證集 (時間序列CV)')
    ]
    
    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 0.95), 
              ncol=4, fontsize=12)
    
    plt.tight_layout()
    plt.savefig('../results/timeseries_cv_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("時間序列交叉驗證視覺化圖表已保存: results/timeseries_cv_comparison.png")

def create_performance_comparison_chart():
    """創建性能比較圖表"""
    
    # 設置中文字體
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 數據
    models = ['Linear\nRegression', 'Ridge\nRegression', 'ElasticNet', 'Random\nForest', 
              'Gradient\nBoosting', 'SVR', 'XGBoost', 'LGBM\nRegressor']
    
    traditional_cv = [0.4521, 0.5638, 0.6892, 0.6527, 0.6234, 0.1587, 0.5725, 0.4810]
    timeseries_cv = [0.6111, 0.6828, 0.7193, 0.6836, 0.6607, 0.1587, 0.6583, 0.4810]
    
    x = np.arange(len(models))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    bars1 = ax.bar(x - width/2, traditional_cv, width, label='傳統交叉驗證', 
                   color='lightcoral', alpha=0.8)
    bars2 = ax.bar(x + width/2, timeseries_cv, width, label='時間序列交叉驗證', 
                   color='lightgreen', alpha=0.8)
    
    # 添加數值標籤
    for i, (v1, v2) in enumerate(zip(traditional_cv, timeseries_cv)):
        ax.text(i - width/2, v1 + 0.01, f'{v1:.3f}', ha='center', va='bottom', fontsize=9)
        ax.text(i + width/2, v2 + 0.01, f'{v2:.3f}', ha='center', va='bottom', fontsize=9)
    
    ax.set_xlabel('模型', fontsize=12)
    ax.set_ylabel('R² 分數', fontsize=12)
    ax.set_title('傳統CV vs 時間序列CV 性能比較', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 添加改善幅度標註
    for i, (v1, v2) in enumerate(zip(traditional_cv, timeseries_cv)):
        improvement = v2 - v1
        if improvement > 0:
            ax.annotate(f'+{improvement:.3f}', 
                       xy=(i + width/2, v2), xytext=(i + width/2, v2 + 0.05),
                       ha='center', va='bottom', fontsize=9, color='green', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('../results/cv_performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("性能比較圖表已保存: results/cv_performance_comparison.png")

def create_data_leakage_diagram():
    """創建數據洩漏問題說明圖"""
    
    # 設置中文字體
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 傳統CV的數據洩漏問題
    ax1.set_title('傳統交叉驗證 - 數據洩漏問題', fontsize=14, fontweight='bold')
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 4)
    
    # 時間軸
    time_points = ['1月', '2月', '3月', '4月', '5月', '6月', '7月', '8月', '9月', '10月']
    ax1.set_xticks(range(10))
    ax1.set_xticklabels(time_points, rotation=45)
    
    # 訓練集 (隨機選擇)
    train_indices = [0, 2, 4, 6, 8, 9]
    val_indices = [1, 3, 5, 7]
    
    for i in train_indices:
        ax1.barh(2, 1, left=i, height=0.8, color='lightblue', alpha=0.7, 
                edgecolor='blue', linewidth=2)
        ax1.text(i + 0.5, 2.4, '訓練', ha='center', va='center', fontsize=10, fontweight='bold')
    
    for i in val_indices:
        ax1.barh(1, 1, left=i, height=0.8, color='red', alpha=0.7, 
                edgecolor='darkred', linewidth=2)
        ax1.text(i + 0.5, 1.4, '驗證', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # 問題標註
    ax1.annotate('問題：未來數據(9月)用於預測過去(1-8月)', 
                xy=(8.5, 2.5), xytext=(5, 3.5),
                arrowprops=dict(arrowstyle='->', color='red', lw=2),
                fontsize=12, color='red', fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    ax1.set_yticks([])
    ax1.set_ylabel('數據分割', fontsize=12)
    
    # 時間序列CV的解決方案
    ax2.set_title('時間序列交叉驗證 - 解決數據洩漏', fontsize=14, fontweight='bold')
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 4)
    
    ax2.set_xticks(range(10))
    ax2.set_xticklabels(time_points, rotation=45)
    
    # 訓練集 (過去)
    train_indices = [0, 1, 2, 3, 4, 5]
    val_indices = [6, 7, 8, 9]
    
    for i in train_indices:
        ax2.barh(2, 1, left=i, height=0.8, color='lightgreen', alpha=0.7, 
                edgecolor='green', linewidth=2)
        ax2.text(i + 0.5, 2.4, '訓練', ha='center', va='center', fontsize=10, fontweight='bold')
    
    for i in val_indices:
        ax2.barh(1, 1, left=i, height=0.8, color='orange', alpha=0.7, 
                edgecolor='darkorange', linewidth=2)
        ax2.text(i + 0.5, 1.4, '驗證', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # 時間箭頭
    ax2.arrow(5.5, 2.4, 0.5, 0, head_width=0.1, head_length=0.1, 
             fc='black', ec='black', linewidth=2)
    ax2.text(6, 2.6, '時間順序', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # 優勢標註
    ax2.annotate('優勢：嚴格保持時間順序\n訓練集永遠在驗證集之前', 
                xy=(7.5, 2.5), xytext=(5, 3.5),
                arrowprops=dict(arrowstyle='->', color='green', lw=2),
                fontsize=12, color='green', fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))
    
    ax2.set_yticks([])
    ax2.set_ylabel('數據分割', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('../results/data_leakage_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("數據洩漏比較圖表已保存: results/data_leakage_comparison.png")

if __name__ == "__main__":
    print("正在創建時間序列交叉驗證的視覺化圖表...")
    
    create_timeseries_cv_visualization()
    create_performance_comparison_chart()
    create_data_leakage_diagram()
    
    print("\n所有視覺化圖表已生成完成！")
    print("生成的圖表：")
    print("1. results/timeseries_cv_comparison.png - 時間序列CV vs 傳統CV 比較")
    print("2. results/cv_performance_comparison.png - 性能比較圖表")
    print("3. results/data_leakage_comparison.png - 數據洩漏問題說明")
