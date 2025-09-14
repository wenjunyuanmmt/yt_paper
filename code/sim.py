import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import Point
from scipy.spatial.distance import cdist
from scipy.optimize import curve_fit
from scipy.stats import gaussian_kde
import matplotlib.font_manager as fm
import math
import os
from pathlib import Path

input_path = '../input/'
output_path = '../output/sim'

class ChargerTaxiVisualizer:
    def __init__(self, buffer_distance=5000):  # 5公里，单位米
        self.buffer_distance = buffer_distance
        self._setup_fonts()
        
    def _setup_fonts(self):
        """设置中文字体支持"""
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'Microsoft YaHei']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 尝试查找可用的中文字体
        chinese_fonts = ['SimHei', 'Microsoft YaHei', 'STHeiti', 'WenQuanYi Micro Hei', 'DejaVu Sans']
        for font in chinese_fonts:
            if any(f.name == font for f in fm.fontManager.ttflist):
                plt.rcParams['font.family'] = font
                break
        else:
            print("警告: 未找到中文字体，可能显示乱码")
    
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
    
    def fit_arrival_probability_function(self, distances, angles):
        """拟合到达概率函数"""
        # 核密度估计
        if len(distances) > 10:  # 增加最小点数要求
            # 距离概率密度函数（指数衰减）
            def distance_pdf(r, a, b):
                return a * np.exp(-b * r)
            
            try:
                # 拟合距离分布
                hist_r, bins_r = np.histogram(distances, bins=min(30, len(distances)//5), density=True)
                bin_centers_r = (bins_r[:-1] + bins_r[1:]) / 2
                popt_r, _ = curve_fit(distance_pdf, bin_centers_r, hist_r, 
                                    p0=[1, 1/2500], maxfev=5000)
                
                # 计算角度分布的集中程度
                if len(angles) > 1:
                    R = np.sqrt(np.mean(np.cos(angles))**2 + np.mean(np.sin(angles))**2)
                    kappa = R * (2 - R**2) / (1 - R**2) if R < 0.97 else 1 / (1 - R)
                    mean_angle = np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles)))
                else:
                    kappa = 0.1
                    mean_angle = 0
                
                return {
                    'distance_params': popt_r,
                    'angle_kappa': kappa,
                    'mean_angle': mean_angle,
                    'total_points': len(distances)
                }
            except Exception as e:
                print(f"拟合失败: {e}")
                return None
        return None
    
    def arrival_probability(self, r, theta, fit_params):
        """计算到达概率"""
        if fit_params is None:
            return 0
        
        a, b = fit_params['distance_params']
        kappa = fit_params['angle_kappa']
        mean_angle = fit_params['mean_angle']
        
        # 距离概率（指数衰减）
        p_distance = a * np.exp(-b * r)
        
        # 角度概率（von Mises分布）
        from scipy.special import i0
        p_angle = np.exp(kappa * np.cos(theta - mean_angle)) / (2 * np.pi * i0(kappa))
        
        # 联合概率（假设独立）
        p_joint = p_distance * p_angle
        
        return p_joint
    
    def plot_polar_scatter_with_probability(self, max_chargers_to_plot=None):
        """为每个充电桩绘制极坐标散点图并拟合概率函数"""
        if max_chargers_to_plot is None:
            max_chargers_to_plot = len(self.chargers)
        
        n_chargers = min(len(self.chargers), max_chargers_to_plot)
        
        # 创建输出目录
        polar_output_dir = Path(output_path) / 'polar_plots'
        polar_output_dir.mkdir(parents=True, exist_ok=True)
        probability_output_dir = Path(output_path) / 'probability_plots'
        probability_output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"为 {n_chargers} 个充电桩绘制极坐标散点图和概率函数...")
        
        all_fit_results = []
        
        for i in range(n_chargers):
            charger = self.chargers.iloc[i]
            charger_id = charger.get('id', f'charger_{i}')
            distances = self.distance_matrix[i, :]
            
            # 找出5km范围内的下车点
            within_5km = distances <= self.buffer_distance
            dropoffs_in_range = self.taxi_dropoffs[within_5km]
            distances_in_range = distances[within_5km]
            
            if len(dropoffs_in_range) < 15:  # 增加最小点数要求
                print(f"充电桩 {charger_id} 5km范围内下车点不足15个，跳过拟合")
                continue
            
            # 获取下车点坐标
            taxi_coords = np.array([(p.x, p.y) for p in dropoffs_in_range.geometry])
            charger_coord = np.array([charger.geometry.x, charger.geometry.y])
            
            # 计算角度
            angles = self.calculate_angles(charger_coord, taxi_coords)
            
            # 拟合概率函数
            fit_params = self.fit_arrival_probability_function(distances_in_range, angles)
            
            if fit_params is None:
                print(f"充电桩 {charger_id} 概率函数拟合失败")
                continue
            
            # 保存拟合结果
            fit_result = {
                'charger_id': charger_id,
                'distance_params': fit_params['distance_params'],
                'angle_kappa': fit_params['angle_kappa'],
                'mean_angle': fit_params['mean_angle'],
                'total_points': fit_params['total_points'],
                'avg_distance': np.mean(distances_in_range),
                'std_distance': np.std(distances_in_range)
            }
            all_fit_results.append(fit_result)
            
            # 创建极坐标概率图
            self._plot_probability_contour(charger, distances_in_range, angles, fit_params, probability_output_dir)
            
            # 创建原始散点图
            self._plot_polar_scatter(charger, distances_in_range, angles, polar_output_dir)
        
        # 保存所有拟合结果
        if all_fit_results:
            fit_df = pd.DataFrame(all_fit_results)
            fit_df.to_csv(output_path + 'arrival_probability_fit_results.csv', index=False, encoding='utf-8-sig')
            print(f"拟合结果已保存到 arrival_probability_fit_results.csv")
            
            # 分析整体拟合结果
            self._analyze_fit_results(fit_df)
        
        return all_fit_results
    
    def _plot_polar_scatter(self, charger, distances, angles, output_dir):
        """绘制极坐标散点图"""
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='polar')
        
        # 绘制散点图
        scatter = ax.scatter(angles, distances, 
                           c=distances, cmap='viridis', 
                           s=50, alpha=0.7, 
                           vmin=0, vmax=self.buffer_distance)
        
        # 设置图表属性 - 使用英文标签避免字体问题
        ax.set_title(f'Charger {charger.get("id", "N/A")} - Taxi Dropoff Distribution\n'
                    f'Total Points: {len(distances)}', fontsize=14, pad=20)
        
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_rlabel_position(45)
        ax.set_rmax(self.buffer_distance)
        
        # 设置角度标签
        ax.set_xticklabels(['N', '45°', 'E', '135°', 'S', '225°', 'W', '315°'])
        
        cbar = plt.colorbar(scatter, ax=ax, pad=0.1)
        cbar.set_label('Distance (meters)', rotation=270, labelpad=15)
        ax.grid(True, alpha=0.3)
        
        charger_id = charger.get('id', f'charger_unknown')
        output_file = output_dir / f'polar_plot_charger_{charger_id}.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_probability_contour(self, charger, distances, angles, fit_params, output_dir):
        """绘制概率等高线图"""
        fig = plt.figure(figsize=(14, 12))
        ax = fig.add_subplot(111, projection='polar')
        
        # 创建网格
        r_grid = np.linspace(100, self.buffer_distance, 100)  # 从100米开始避免中心奇异值
        theta_grid = np.linspace(-np.pi, np.pi, 100)
        R, Theta = np.meshgrid(r_grid, theta_grid)
        
        # 计算概率
        prob_grid = np.zeros_like(R)
        for i in range(len(theta_grid)):
            for j in range(len(r_grid)):
                prob_grid[i, j] = self.arrival_probability(R[i, j], Theta[i, j], fit_params)
        
        # 绘制等高线
        contour = ax.contourf(Theta, R, prob_grid, 20, cmap='plasma', alpha=0.8)
        
        # 绘制原始数据点
        scatter = ax.scatter(angles, distances, color='white', s=30, alpha=0.6, edgecolors='black')
        
        # 设置图表属性 - 使用英文
        ax.set_title(f'Charger {charger.get("id", "N/A")} - Arrival Probability Distribution\n'
                    f'Fit params: a={fit_params["distance_params"][0]:.3f}, '
                    f'b={fit_params["distance_params"][1]:.6f}, '
                    f'κ={fit_params["angle_kappa"]:.2f}', fontsize=12, pad=20)
        
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_rlabel_position(45)
        ax.set_rmax(self.buffer_distance)
        ax.set_xticklabels(['N', '45°', 'E', '135°', 'S', '225°', 'W', '315°'])
        
        cbar = plt.colorbar(contour, ax=ax, pad=0.1)
        cbar.set_label('Arrival Probability Density', rotation=270, labelpad=15)
        ax.grid(True, alpha=0.3)
        
        charger_id = charger.get('id', f'charger_unknown')
        output_file = output_dir / f'probability_plot_charger_{charger_id}.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _analyze_fit_results(self, fit_df):
        """分析拟合结果"""
        print("\n=== Probability Function Fitting Results Analysis ===")
        print(f"Successfully fitted chargers: {len(fit_df)}")
        print(f"Average decay coefficient b: {fit_df['distance_params'].apply(lambda x: x[1]).mean():.6f}")
        print(f"Average angle concentration κ: {fit_df['angle_kappa'].mean():.2f}")
        print(f"Average coverage points: {fit_df['total_points'].mean():.1f}")
        
        # 绘制参数分布
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 衰减系数分布
        b_values = fit_df['distance_params'].apply(lambda x: x[1])
        axes[0,0].hist(b_values, bins=20, alpha=0.7, color='blue', edgecolor='black')
        axes[0,0].set_title('Distance Decay Coefficient Distribution')
        axes[0,0].set_xlabel('Decay Coefficient b')
        axes[0,0].set_ylabel('Frequency')
        axes[0,0].grid(True, alpha=0.3)
        
        # 角度集中度分布
        axes[0,1].hist(fit_df['angle_kappa'], bins=20, alpha=0.7, color='green', edgecolor='black')
        axes[0,1].set_title('Angle Concentration Distribution')
        axes[0,1].set_xlabel('Concentration κ')
        axes[0,1].set_ylabel('Frequency')
        axes[0,1].grid(True, alpha=0.3)
        
        # 平均距离分布
        axes[1,0].hist(fit_df['avg_distance'], bins=20, alpha=0.7, color='orange', edgecolor='black')
        axes[1,0].set_title('Average Distance Distribution')
        axes[1,0].set_xlabel('Average Distance (meters)')
        axes[1,0].set_ylabel('Frequency')
        axes[1,0].grid(True, alpha=0.3)
        
        # 覆盖点数分布
        axes[1,1].hist(fit_df['total_points'], bins=20, alpha=0.7, color='red', edgecolor='black')
        axes[1,1].set_title('Coverage Points Distribution')
        axes[1,1].set_xlabel('Number of Coverage Points')
        axes[1,1].set_ylabel('Frequency')
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path + 'probability_fit_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

# 使用示例
def main():
    # 初始化可视化器
    visualizer = ChargerTaxiVisualizer(buffer_distance=5000)  # 5公里
    
    # 加载数据
    chargers, taxi_dropoffs = visualizer.load_data('../input/chargers.csv', '../input/taxis.csv')
    
    # 计算距离矩阵
    visualizer.calculate_distances()
    
    # 绘制极坐标散点图并拟合概率函数
    print("Fitting arrival probability functions...")
    fit_results = visualizer.plot_polar_scatter_with_probability(max_chargers_to_plot=2000)  # 限制数量
    
    if fit_results:
        print(f"Successfully fitted {len(fit_results)} chargers")
    else:
        print("No successful fittings")

if __name__ == "__main__":
    main()