import numpy as np
import os
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from scipy.spatial.distance import cdist
from scipy.stats import norm
import matplotlib.pyplot as plt
import matplotlib.colors as colors

input_path = '../input/'
output_path = '../output/analy/'

class ChargingReliabilityAnalyzer:
    def __init__(self, alpha0=0.95, d0=5000, beta=0.001, 
                 default_capacity=1, default_demand_weight=1):
        self.alpha0 = alpha0  # 可靠性约束
        self.d0 = d0          # 距离阈值(米)
        self.beta = beta      # 距离衰减系数
        self.default_capacity = default_capacity  # 默认容量值
        self.default_demand_weight = default_demand_weight  # 默认需求权重值
        
    def load_data(self, chargers_file, taxis_file):
        """加载充电桩和出租车数据"""
        # 加载充电桩数据
        chargers_df = pd.read_csv(chargers_file, encoding='gbk')
        
        # 为充电桩添加恒定容量值
        if 'capacity' not in chargers_df.columns:
            chargers_df['capacity'] = self.default_capacity
            print(f"为充电桩添加恒定容量值: {self.default_capacity}")
        
        chargers_gdf = gpd.GeoDataFrame(
            chargers_df,
            geometry=gpd.points_from_xy(chargers_df.lon, chargers_df.lat),
            crs="EPSG:4326"
        )
        
        # 加载出租车数据（使用充电前位置作为需求点）
        taxis_df = pd.read_csv(taxis_file)
        
        # 为出租车添加恒定需求权重值
        if 'demand_weight' not in taxis_df.columns:
            taxis_df['demand_weight'] = self.default_demand_weight
            print(f"为出租车添加恒定需求权重值: {self.default_demand_weight}")
        
        demand_gdf = gpd.GeoDataFrame(
            taxis_df,
            geometry=gpd.points_from_xy(taxis_df.lon0, taxis_df.lat0),
            crs="EPSG:4326"
        )
        
        # 转换为投影坐标系（米为单位）
        self.chargers = chargers_gdf.to_crs(epsg=3857)
        self.demand_points = demand_gdf.to_crs(epsg=3857)
        
        print(f"加载完成: {len(self.chargers)} 个充电桩, {len(self.demand_points)} 个需求点")
        print(f"充电桩容量范围: {self.chargers['capacity'].min()} - {self.chargers['capacity'].max()}")
        print(f"需求权重范围: {self.demand_points['demand_weight'].min()} - {self.demand_points['demand_weight'].max()}")
        
        return self.chargers, self.demand_points
    
    def calculate_reliable_distance_matrix(self):
        """计算可靠距离矩阵"""
        # 获取坐标
        demand_coords = np.array([(p.x, p.y) for p in self.demand_points.geometry])
        charger_coords = np.array([(c.x, c.y) for c in self.chargers.geometry])
        
        # 计算欧氏距离矩阵（米）
        mu_matrix = cdist(demand_coords, charger_coords, metric='euclidean')
        
        # 估计距离的标准差（这里假设为距离的20%，可根据实际数据调整）
        sigma_matrix = mu_matrix * 0.2
        
        # 计算可靠距离（假设距离服从正态分布）
        reliable_dist = norm.ppf(self.alpha0, loc=mu_matrix, scale=sigma_matrix)
        
        # 处理可能的NaN值（当alpha0接近1时可能出现）
        reliable_dist = np.nan_to_num(reliable_dist, nan=mu_matrix * 2)
        
        self.distance_matrix = reliable_dist
        print(f"距离矩阵计算完成: {reliable_dist.shape}")
        return reliable_dist
    
    def distance_decay(self, d):
        """距离衰减函数（指数衰减）"""
        return np.exp(-self.beta * d)
    
    def calculate_reliability_accessibility(self):
        """计算可靠性可达性"""
        n_demand = len(self.demand_points)
        n_chargers = len(self.chargers)
        
        # Step 1: 计算每个充电桩的可靠供给-需求比 R_j
        R_j = np.zeros(n_chargers)
        
        for j in range(n_chargers):
            d_j = self.distance_matrix[:, j]  # 所有需求点到充电桩j的可靠距离
            in_catchment = d_j <= self.d0     # 在服务范围内的点
            
            if np.any(in_catchment):
                weights = self.demand_points['demand_weight'].values[in_catchment]
                decay_weights = weights * self.distance_decay(d_j[in_catchment])
                total_weighted_demand = np.sum(decay_weights)
                
                if total_weighted_demand > 0:
                    R_j[j] = self.chargers['capacity'].iloc[j] / total_weighted_demand
                else:
                    R_j[j] = 0
            else:
                R_j[j] = 0
        
        # Step 2: 计算每个需求点的可靠可达性 A_i
        A_i = np.zeros(n_demand)
        
        for i in range(n_demand):
            d_i = self.distance_matrix[i, :]  # 需求点i到所有充电桩的可靠距离
            in_catchment = d_i <= self.d0     # 可达的充电桩
            
            if np.any(in_catchment):
                accessibility = np.sum(R_j[in_catchment] * self.distance_decay(d_i[in_catchment]))
                A_i[i] = accessibility
            else:
                A_i[i] = 0
        
        # 将结果添加到GeoDataFrame
        self.demand_points['reliability_accessibility'] = A_i
        self.chargers['service_ratio'] = R_j
        
        print(f"可达性计算完成: 平均可达性 = {np.mean(A_i):.4f}")
        return A_i, R_j
    
    def visualize_results(self, save_path=1):
        """可视化结果（不使用在线底图）"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # 绘制充电桩服务比率
        scatter1 = ax1.scatter(
            self.chargers.geometry.x, 
            self.chargers.geometry.y,
            c=self.chargers['service_ratio'],
            cmap='YlOrRd',
            s=100,
            alpha=0.8,
            edgecolors='black',
            linewidth=0.5
        )
        ax1.set_title('Charging Station Service Ratio')
        ax1.set_xlabel('X Coordinate')
        ax1.set_ylabel('Y Coordinate')
        plt.colorbar(scatter1, ax=ax1, label='Service Ratio (R_j)')
        ax1.grid(True, alpha=0.3)
        
        # 绘制需求点可达性
        scatter2 = ax2.scatter(
            self.demand_points.geometry.x,
            self.demand_points.geometry.y,
            c=self.demand_points['reliability_accessibility'],
            cmap='viridis',
            s=30,
            alpha=0.6
        )
        # 叠加充电桩位置
        ax2.scatter(
            self.chargers.geometry.x,
            self.chargers.geometry.y,
            color='red',
            s=50,
            alpha=0.8,
            edgecolors='black',
            linewidth=1,
            label='Charging Stations'
        )
        ax2.set_title('Reliability-based Accessibility')
        ax2.set_xlabel('X Coordinate')
        ax2.set_ylabel('Y Coordinate')
        plt.colorbar(scatter2, ax=ax2, label='Accessibility (A_i)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            save_path = os.path.join(output_path, save_path)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        #plt.show()
    
    def plot_accessibility_distribution(self):
        """绘制可达性分布直方图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # 充电桩服务比率分布
        ax1.hist(self.chargers['service_ratio'], bins=30, alpha=0.7, color='orange', edgecolor='black')
        ax1.set_title('Distribution of Charging Station Service Ratios')
        ax1.set_xlabel('Service Ratio (R_j)')
        ax1.set_ylabel('Frequency')
        ax1.grid(True, alpha=0.3)
        
        # 需求点可达性分布
        ax2.hist(self.demand_points['reliability_accessibility'], bins=50, alpha=0.7, color='green', edgecolor='black')
        ax2.set_title('Distribution of Accessibility Scores')
        ax2.set_xlabel('Accessibility (A_i)')
        ax2.set_ylabel('Frequency')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(output_path, 'accessibility_distribution.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        #plt.show()
    
    def calculate_equity_metrics(self):
        """计算公平性指标"""
        accessibility = self.demand_points['reliability_accessibility'].values
        weights = self.demand_points['demand_weight'].values
        
        # 加权基尼系数
        sorted_idx = np.argsort(accessibility)
        sorted_access = accessibility[sorted_idx]
        sorted_weights = weights[sorted_idx]
        
        cum_weights = np.cumsum(sorted_weights) / np.sum(sorted_weights)
        cum_access = np.cumsum(sorted_access * sorted_weights) / np.sum(sorted_access * sorted_weights)
        
        # 计算基尼系数
        gini = np.sum((cum_weights[:-1] * cum_access[1:]) - (cum_weights[1:] * cum_access[:-1]))
        
        metrics = {
            'gini_coefficient': gini,
            'mean_accessibility': np.average(accessibility, weights=weights),
            'std_accessibility': np.sqrt(np.average((accessibility - np.average(accessibility, weights=weights))**2, weights=weights)),
            'min_accessibility': np.min(accessibility),
            'max_accessibility': np.max(accessibility),
            'median_accessibility': np.median(accessibility)
        }
        
        print("公平性指标计算结果:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")
        
        return metrics

    def save_results(self):
        """保存结果到文件"""
        # 保存为CSV文件
        csv_demand_with_accessibility_path = os.path.join(output_path, 'demand_with_accessibility.csv')
        csv_chargers_with_service_ratio_path = os.path.join(output_path, 'chargers_with_service_ratio.csv')
        self.demand_points.to_csv(csv_demand_with_accessibility_path, index=False)
        self.chargers.to_csv(csv_chargers_with_service_ratio_path, index=False)
        
        # 保存为GeoJSON文件
        json_demand_with_accessibility_path = os.path.join(output_path, 'demand_with_accessibility.geojson')
        json_chargers_with_service_ratio_path = os.path.join(output_path, 'chargers_with_service_ratio.geojson')
        self.demand_points.to_file(json_demand_with_accessibility_path, driver='GeoJSON')
        self.chargers.to_file(json_chargers_with_service_ratio_path, driver='GeoJSON')
        
        print("结果已保存为CSV和GeoJSON格式")

# 使用示例
def main():
    # 初始化分析器 - 在这里设置恒定值
    analyzer = ChargingReliabilityAnalyzer(
        alpha0=0.95, 
        d0=5000, 
        beta=0.001,
        default_capacity=1,      # 所有充电桩容量设为1
        default_demand_weight=1  # 所有需求点权重设为1
    )
    
    # 加载数据
    chargers, demand_points = analyzer.load_data('../input/chargers.csv', '../input/taxis.csv')
    
    # 计算可靠距离矩阵
    analyzer.calculate_reliable_distance_matrix()
    
    # 计算可达性
    accessibility, service_ratios = analyzer.calculate_reliability_accessibility()
    
    # 计算公平性指标
    equity_metrics = analyzer.calculate_equity_metrics()
    
    # 可视化结果（不使用在线底图）
    analyzer.visualize_results('reliability_accessibility_map.png')
    
    # 绘制分布直方图
    analyzer.plot_accessibility_distribution()
    
    # 保存结果
    analyzer.save_results()
    
    print("分析完成！")

if __name__ == "__main__":
    main()