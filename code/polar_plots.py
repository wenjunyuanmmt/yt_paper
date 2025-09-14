import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import Point
from scipy.spatial.distance import cdist
import math
import os
from pathlib import Path

input_path = '../input/'
output_path = '../output/polar_plots/'

class ChargerTaxiVisualizer:
    def __init__(self, buffer_distance=5000):  # 5公里，单位米
        self.buffer_distance = buffer_distance
        
    def load_data(self, chargers_file, taxis_file):
        """加载充电桩和出租车数据"""
        print("正在加载数据...")
        
        # 加载充电桩数据
        chargers_df = pd.read_csv(chargers_file, encoding='gbk')
        chargers_gdf = gpd.GeoDataFrame(
            chargers_df,
            geometry=gpd.points_from_xy(chargers_df.lon, chargers_df.lat),
            crs="EPSG:4326"
        )
        
        # 加载出租车数据（使用充电后位置作为下车点）
        taxis_df = pd.read_csv(taxis_file)
        taxis_gdf = gpd.GeoDataFrame(
            taxis_df,
            geometry=gpd.points_from_xy(taxis_df.lon0, taxis_df.lat0),
            crs="EPSG:4326"
        )
        
        # 转换为投影坐标系（米为单位）
        self.chargers = chargers_gdf.to_crs(epsg=3857)
        self.taxi_dropoffs = taxis_gdf.to_crs(epsg=3857)
        
        print(f"数据加载完成: {len(self.chargers)} 个充电桩, {len(self.taxi_dropoffs)} 个出租车下车点")
        return self.chargers, self.taxi_dropoffs
    
    def calculate_distances(self):
        """计算每个充电桩到所有下车点的距离"""
        print("正在计算距离矩阵...")
        
        # 获取坐标
        charger_coords = np.array([(p.x, p.y) for p in self.chargers.geometry])
        taxi_coords = np.array([(p.x, p.y) for p in self.taxi_dropoffs.geometry])
        
        # 计算距离矩阵（欧氏距离，单位米）
        self.distance_matrix = cdist(charger_coords, taxi_coords, metric='euclidean')
        print(f"距离矩阵计算完成: {self.distance_matrix.shape}")
        
        return self.distance_matrix
    
    def calculate_angles(self, charger_coord, taxi_coords):
        """计算下车点相对于充电桩的角度（弧度）"""
        dx = taxi_coords[:, 0] - charger_coord[0]
        dy = taxi_coords[:, 1] - charger_coord[1]
        angles = np.arctan2(dy, dx)  # 返回的角度范围是 [-π, π]
        return angles
    
    def plot_polar_scatter_for_each_charger(self, max_chargers_to_plot=None):
        """为每个充电桩绘制极坐标散点图"""
        if max_chargers_to_plot is None:
            max_chargers_to_plot = len(self.chargers)
        
        n_chargers = min(len(self.chargers), max_chargers_to_plot)
        
        # 创建输出目录
        polar_output_dir = Path(output_path) / 'polar_plots'
        polar_output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"为 {n_chargers} 个充电桩绘制极坐标散点图...")
        
        for i in range(n_chargers):
            charger = self.chargers.iloc[i]
            distances = self.distance_matrix[i, :]
            
            # 找出5km范围内的下车点
            within_5km = distances <= self.buffer_distance
            dropoffs_in_range = self.taxi_dropoffs[within_5km]
            distances_in_range = distances[within_5km]
            
            if len(dropoffs_in_range) == 0:
                print(f"充电桩 {charger.get('id', i)} 5km范围内无下车点，跳过极坐标图")
                continue
            
            # 获取下车点坐标
            taxi_coords = np.array([(p.x, p.y) for p in dropoffs_in_range.geometry])
            charger_coord = np.array([charger.geometry.x, charger.geometry.y])
            
            # 计算角度
            angles = self.calculate_angles(charger_coord, taxi_coords)
            
            # 创建极坐标图
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='polar')
            
            # 绘制散点图
            scatter = ax.scatter(angles, distances_in_range, 
                               c=distances_in_range, cmap='viridis', 
                               s=50, alpha=0.7, 
                               vmin=0, vmax=self.buffer_distance)
            
            # 设置图表属性
            ax.set_title(f'充电桩 {charger.get("id", i)} - 5km范围内下车点分布\n'
                        f'总下车点: {len(dropoffs_in_range)}个', fontsize=14, pad=20)
            
            # 设置角度标签
            ax.set_theta_zero_location('N')  # 0度在顶部（北）
            ax.set_theta_direction(-1)  # 角度顺时针增加
            
            # 设置距离标签
            ax.set_rlabel_position(45)  # 距离标签位置
            ax.set_rmax(self.buffer_distance)  # 最大半径
            
            # 添加颜色条
            cbar = plt.colorbar(scatter, ax=ax, pad=0.1)
            cbar.set_label('距离 (米)', rotation=270, labelpad=15)
            
            # 添加网格
            ax.grid(True, alpha=0.3)
            
            # 添加5km范围圆
            circle = plt.Circle((0, 0), self.buffer_distance, 
                              transform=ax.transData._b, 
                              color='red', alpha=0.1, linestyle='--')
            ax.add_patch(circle)
            
            plt.tight_layout()
            
            # 保存图像
            charger_id = charger.get('id', f'charger_{i}')
            output_file = polar_output_dir / f'polar_plot_charger_{charger_id}.png'
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"已保存充电桩 {charger_id} 的极坐标图: {output_file}")
    
    def plot_individual_charger_coverage(self, max_chargers_to_plot=10):
        """为每个充电桩单独绘制5km范围内的下车点分布"""
        n_chargers = min(len(self.chargers), max_chargers_to_plot)
        
        # 计算每行每列的子图数量
        n_cols = min(3, n_chargers)
        n_rows = math.ceil(n_chargers / n_cols)
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows))
        axes = axes.flatten() if n_chargers > 1 else [axes]
        
        for i in range(n_chargers):
            ax = axes[i]
            charger = self.chargers.iloc[i]
            distances = self.distance_matrix[i, :]
            
            # 找出5km范围内的下车点
            within_5km = distances <= self.buffer_distance
            dropoffs_in_range = self.taxi_dropoffs[within_5km]
            
            # 绘制充电桩位置
            ax.scatter(charger.geometry.x, charger.geometry.y, 
                      color='red', s=200, marker='*', label='充电桩', zorder=5)
            
            # 绘制下车点
            if len(dropoffs_in_range) > 0:
                ax.scatter(dropoffs_in_range.geometry.x, dropoffs_in_range.geometry.y,
                          color='blue', s=30, alpha=0.6, label='出租车下车点')
            
            # 绘制5km范围圆
            circle = plt.Circle((charger.geometry.x, charger.geometry.y), 
                               self.buffer_distance, 
                               color='green', alpha=0.2, label='5km范围')
            ax.add_patch(circle)
            
            # 设置图表属性
            ax.set_title(f'充电桩 {charger.get("id", i)}\n5km内下车点: {len(dropoffs_in_range)}个')
            ax.set_xlabel('X坐标 (米)')
            ax.set_ylabel('Y坐标 (米)')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_aspect('equal')
            
            # 设置合适的显示范围
            buffer_margin = self.buffer_distance * 1.2
            ax.set_xlim(charger.geometry.x - buffer_margin, charger.geometry.x + buffer_margin)
            ax.set_ylim(charger.geometry.y - buffer_margin, charger.geometry.y + buffer_margin)
        
        # 隐藏多余的子图
        for j in range(n_chargers, len(axes)):
            axes[j].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(output_path +'individual_charger_coverage.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_all_chargers_overview(self):
        """绘制所有充电桩和下车点的总览图"""
        plt.figure(figsize=(12, 10))
        
        # 绘制所有下车点
        plt.scatter(self.taxi_dropoffs.geometry.x, self.taxi_dropoffs.geometry.y,
                   color='blue', s=10, alpha=0.5, label='出租车下车点')
        
        # 绘制所有充电桩
        plt.scatter(self.chargers.geometry.x, self.chargers.geometry.y,
                   color='red', s=100, marker='*', label='充电桩')
        
        # 为每个充电桩绘制5km范围圆
        for _, charger in self.chargers.iterrows():
            circle = plt.Circle((charger.geometry.x, charger.geometry.y), 
                               self.buffer_distance, 
                               color='green', alpha=0.1)
            plt.gca().add_patch(circle)
        
        plt.title(f'所有充电桩5km覆盖范围\n总充电桩: {len(self.chargers)}个, 总下车点: {len(self.taxi_dropoffs)}个')
        plt.xlabel('X坐标 (米)')
        plt.ylabel('Y坐标 (米)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        
        plt.tight_layout()
        plt.savefig(output_path +'all_chargers_overview.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def calculate_coverage_statistics(self):
        """计算覆盖统计信息"""
        coverage_stats = []
        
        for i, charger in self.chargers.iterrows():
            distances = self.distance_matrix[i, :]
            within_5km = distances <= self.buffer_distance
            dropoffs_in_range = self.taxi_dropoffs[within_5km]
            
            stats = {
                'charger_id': charger.get('id', i),
                'total_dropoffs_in_range': len(dropoffs_in_range),
                'coverage_percentage': len(dropoffs_in_range) / len(self.taxi_dropoffs) * 100 if len(self.taxi_dropoffs) > 0 else 0,
                'min_distance': np.min(distances) if len(distances) > 0 else 0,
                'max_distance': np.max(distances) if len(distances) > 0 else 0,
                'mean_distance': np.mean(distances) if len(distances) > 0 else 0
            }
            coverage_stats.append(stats)
        
        # 转换为DataFrame并排序
        stats_df = pd.DataFrame(coverage_stats)
        stats_df = stats_df.sort_values('total_dropoffs_in_range', ascending=False)
        
        return stats_df
    
    def plot_coverage_statistics(self, stats_df):
        """绘制覆盖统计图表"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 每个充电桩覆盖的下车点数量
        ax1.bar(range(len(stats_df)), stats_df['total_dropoffs_in_range'])
        ax1.set_title('每个充电桩5km内下车点数量')
        ax1.set_xlabel('充电桩索引')
        ax1.set_ylabel('下车点数量')
        ax1.grid(True, alpha=0.3)
        
        # 2. 覆盖率的直方图
        ax2.hist(stats_df['total_dropoffs_in_range'], bins=30, alpha=0.7, color='orange', edgecolor='black')
        ax2.set_title('下车点数量分布')
        ax2.set_xlabel('5km内下车点数量')
        ax2.set_ylabel('充电桩数量')
        ax2.grid(True, alpha=0.3)
        
        # 3. 距离统计
        distance_stats = ['min_distance', 'mean_distance', 'max_distance']
        colors = ['lightblue', 'lightgreen', 'lightcoral']
        for i, stat in enumerate(distance_stats):
            ax3.bar(stat, stats_df[stat].mean(), color=colors[i], alpha=0.7, label=stat)
        ax3.set_title('平均距离统计')
        ax3.set_ylabel('距离 (米)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 覆盖率饼图
        coverage_bins = [0, 10, 50, 100, 500, float('inf')]
        labels = ['0-10', '11-50', '51-100', '101-500', '500+']
        coverage_counts = pd.cut(stats_df['total_dropoffs_in_range'], bins=coverage_bins, labels=labels).value_counts()
        ax4.pie(coverage_counts, labels=coverage_counts.index, autopct='%1.1f%%', startangle=90)
        ax4.set_title('充电桩按覆盖下车点数量分类')
        
        plt.tight_layout()
        plt.savefig(output_path + 'coverage_statistics.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return stats_df

# 使用示例
def main():
    # 初始化可视化器
    visualizer = ChargerTaxiVisualizer(buffer_distance=5000)  # 5公里
    
    # 加载数据
    chargers, taxi_dropoffs = visualizer.load_data('../input/chargers.csv', '../input/taxis.csv')
    
    # 计算距离矩阵
    visualizer.calculate_distances()
    
    # 绘制总览图
    print("绘制总览图...")
    visualizer.plot_all_chargers_overview()
    
    # 绘制每个充电桩的极坐标散点图
    print("绘制极坐标散点图...")
    visualizer.plot_polar_scatter_for_each_charger(max_chargers_to_plot=None)  # 为所有充电桩绘制
    
    # 绘制每个充电桩的详细覆盖图（最多显示10个）
    print("绘制单个充电桩覆盖图...")
    visualizer.plot_individual_charger_coverage(max_chargers_to_plot=10)
    
    # 计算并显示统计信息
    print("计算统计信息...")
    stats_df = visualizer.calculate_coverage_statistics()
    
    print("\n覆盖统计摘要:")
    print(f"总下车点数量: {len(taxi_dropoffs)}")
    print(f"平均每个充电桩覆盖的下车点数量: {stats_df['total_dropoffs_in_range'].mean():.1f}")
    print(f"覆盖下车点最多的充电桩: {stats_df.iloc[0]['charger_id']} (覆盖{stats_df.iloc[0]['total_dropoffs_in_range']}个)")
    print(f"覆盖下车点最少的充电桩: {stats_df.iloc[-1]['charger_id']} (覆盖{stats_df.iloc[-1]['total_dropoffs_in_range']}个)")
    
    # 绘制统计图表
    visualizer.plot_coverage_statistics(stats_df)
    
    # 保存统计结果
    stats_df.to_csv(output_path + 'charger_coverage_statistics.csv', index=False)
    print("统计结果已保存到 charger_coverage_statistics.csv")

if __name__ == "__main__":
    main()