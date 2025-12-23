# coding=utf-8
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import pandas as pd
import os

# ============================ 配置类 ============================
class Config:
    """简化配置"""
    # 数据配置
    clean_columns = ['T_SONIC', 'CO2_density', 'CO2_density_fast_tmpr', 
                     'H2O_density', 'H2O_sig_strgth', 'CO2_sig_strgth']
    
    @property
    def noisy_columns(self):
        return ['Error_' + col for col in self.clean_columns]
    
    train_data_path = r'D:\乔的收纳箱\作业\机器学习\大赛\项目\加噪数据集\modified_数据集Time_Series661_detail.dat'
    test_data_path = r'D:\乔的收纳箱\作业\机器学习\大赛\项目\加噪数据集\modified_数据集Time_Series662_detail.dat'
    
    # 模型配置
    window_size = 128
    stride = 64
    d_model = 256
    nhead = 8
    num_layers = 4
    dim_feedforward = 512
    dropout = 0.1
    num_channels = 6
    
    # 训练配置
    batch_size = 32
    learning_rate = 1e-3
    epochs = 10
    train_ratio = 0.8

# ============================ 简化Transformer模型 ============================
class SimpleTransformerDenoiser(nn.Module):
    """简化Transformer去噪模型"""
    
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        
        # 输入投影
        self.input_projection = nn.Linear(config.num_channels, config.d_model)
        
        # 简单位置编码
        self.pos_encoding = self._create_positional_encoding(config.d_model, 1000)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation='relu',
            batch_first=True,
            norm_first=True
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)
        
        # 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model // 2, config.num_channels)
        )
        
    def _create_positional_encoding(self, d_model, max_len):
        """创建简单的位置编码"""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        return pe.unsqueeze(0)  # (1, max_len, d_model)
    
    def forward(self, x):
        # x: (batch_size, channels, seq_len)
        batch_size, channels, seq_len = x.shape
        
        # 转置为 (batch_size, seq_len, channels)
        x = x.transpose(1, 2)
        
        # 输入投影
        x = self.input_projection(x)
        
        # 添加位置编码
        if seq_len <= self.pos_encoding.size(1):
            x = x + self.pos_encoding[:, :seq_len, :].to(x.device)
        
        # Transformer编码
        x = self.transformer(x)
        
        # 输出层
        x = self.output_layer(x)
        
        # 转置回 (batch_size, channels, seq_len)
        x = x.transpose(1, 2)
        
        return x

# ============================ 数据预处理 ============================
def create_sliding_windows(data, window_size, stride):
    """创建滑动窗口"""
    windows = []
    n_samples = data.shape[0]
    
    for start_idx in range(0, n_samples - window_size + 1, stride):
        end_idx = start_idx + window_size
        window = data[start_idx:end_idx]
        windows.append(window)
    
    return np.array(windows)

def preprocess_data(clean_data, noisy_data, window_size=128, stride=64):
    """预处理数据"""
    # 简单标准化
    clean_mean = clean_data.mean(axis=0)
    clean_std = clean_data.std(axis=0)
    clean_std[clean_std == 0] = 1.0  # 避免除零
    
    clean_scaled = (clean_data - clean_mean) / clean_std
    noisy_scaled = (noisy_data - clean_mean) / clean_std
    
    # 创建窗口
    clean_windows = create_sliding_windows(clean_scaled, window_size, stride)
    noisy_windows = create_sliding_windows(noisy_scaled, window_size, stride)
    
    return noisy_windows, clean_windows, clean_mean, clean_std

# ============================ 数据集 ============================
class TimeSeriesDataset(Dataset):
    """时间序列数据集"""
    
    def __init__(self, noisy_windows, clean_windows):
        # 转为 (batch, channels, seq_len) 格式
        self.noisy_windows = torch.FloatTensor(noisy_windows).transpose(1, 2)
        self.clean_windows = torch.FloatTensor(clean_windows).transpose(1, 2)
        
    def __len__(self):
        return len(self.noisy_windows)
    
    def __getitem__(self, idx):
        return self.noisy_windows[idx], self.clean_windows[idx]

# ============================ 训练器 ============================
class SimpleTrainer:
    """简化训练器"""
    
    def __init__(self, model, train_loader, val_loader, config, device):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # 使用简单损失函数
        self.criterion = nn.MSELoss()
        
        # 使用简单优化器
        self.optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
        
        # 学习率调度器
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=5, gamma=0.5)
        
        self.train_losses = []
        self.val_losses = []
    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        
        for noisy, clean in self.train_loader:
            noisy = noisy.to(self.device)
            clean = clean.to(self.device)
            
            self.optimizer.zero_grad()
            
            # 前向传播
            denoised = self.model(noisy)
            
            # 计算损失
            loss = self.criterion(denoised, clean)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    def validate(self):
        """验证"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for noisy, clean in self.val_loader:
                noisy = noisy.to(self.device)
                clean = clean.to(self.device)
                
                denoised = self.model(noisy)
                loss = self.criterion(denoised, clean)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        return avg_loss
    
    def train(self):
        """训练模型"""
        print("开始训练...")
        
        for epoch in range(self.config.epochs):
            train_loss = self.train_epoch()
            val_loss = self.validate()
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            # 更新学习率
            self.scheduler.step()
            
            print(f"Epoch {epoch+1}/{self.config.epochs}: "
                  f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                  f"LR: {self.optimizer.param_groups[0]['lr']:.2e}")
            
            # 保存最佳模型
            if val_loss == min(self.val_losses):
                self.save_checkpoint()
        
        return min(self.val_losses)
    
    def save_checkpoint(self):
        """保存模型"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
        torch.save(checkpoint, 'simple_transformer_denoiser.pth')
        print("保存最佳模型")

# ============================ 推理器 ============================
class SimpleInference:
    """简化推理器"""
    
    def __init__(self, model_path, device, clean_mean, clean_std, window_size=128, stride=64):
        self.device = device
        self.clean_mean = clean_mean
        self.clean_std = clean_std
        self.window_size = window_size
        self.stride = stride
        
        # 加载模型
        self.model = SimpleTransformerDenoiser(Config())
        checkpoint = torch.load(model_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        print(f"加载模型完成")
    
    def denoise_sequence(self, noisy_sequence):
        """去噪整个序列"""
        # 标准化
        noisy_scaled = (noisy_sequence - self.clean_mean) / self.clean_std
        
        # 创建窗口
        windows = create_sliding_windows(noisy_scaled, self.window_size, self.stride)
        
        if len(windows) == 0:
            # 如果数据太少，直接处理
            window_tensor = torch.FloatTensor(noisy_scaled).transpose(0, 1).unsqueeze(0)
            window_tensor = window_tensor.to(self.device)
            
            with torch.no_grad():
                denoised_window = self.model(window_tensor)
            
            denoised = denoised_window.squeeze(0).cpu().numpy().T
        else:
            # 处理所有窗口
            denoised_windows = []
            
            with torch.no_grad():
                for window in windows:
                    window_tensor = torch.FloatTensor(window).transpose(0, 1).unsqueeze(0)
                    window_tensor = window_tensor.to(self.device)
                    
                    denoised_window = self.model(window_tensor)
                    denoised_windows.append(denoised_window.squeeze(0).cpu().numpy().T)
            
            # 重构完整序列（简单平均）
            original_length = len(noisy_sequence)
            n_channels = noisy_sequence.shape[1]
            
            reconstructed = np.zeros((original_length, n_channels))
            count = np.zeros(original_length)
            
            for i, window in enumerate(denoised_windows):
                start_idx = i * self.stride
                end_idx = min(start_idx + self.window_size, original_length)
                window_len = end_idx - start_idx
                
                reconstructed[start_idx:end_idx] += window[:window_len]
                count[start_idx:end_idx] += 1
            
            # 避免除零
            count[count == 0] = 1
            denoised = reconstructed / count[:, np.newaxis]
        
        # 反标准化
        denoised = denoised * self.clean_std + self.clean_mean
        
        return denoised

# ============================ 主函数 ============================
def main():
    """主函数"""
    torch.manual_seed(42)
    np.random.seed(42)
    
    config = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 1. 加载数据
    print("\n1. 加载数据...")
    try:
        df_train = pd.read_csv(config.train_data_path)
        print(f"训练数据形状: {df_train.shape}")
    except Exception as e:
        print(f"加载数据失败: {e}")
        return
    
    # 检查列是否存在
    available_clean = [col for col in config.clean_columns if col in df_train.columns]
    available_noisy = [col for col in config.noisy_columns if col in df_train.columns]
    
    if len(available_clean) == 0 or len(available_noisy) == 0:
        print("错误：数据集中找不到需要的列")
        print(f"数据集中的列: {df_train.columns.tolist()}")
        return
    
    clean_data = df_train[available_clean].values
    noisy_data = df_train[available_noisy].values
    
    print(f"Clean数据形状: {clean_data.shape}")
    print(f"Noisy数据形状: {noisy_data.shape}")
    
    # 2. 预处理
    print("\n2. 预处理数据...")
    noisy_windows, clean_windows, clean_mean, clean_std = preprocess_data(
        clean_data, noisy_data, config.window_size, config.stride
    )
    
    print(f"窗口数: {len(noisy_windows)}")
    print(f"窗口形状: {noisy_windows.shape}")
    
    # 3. 创建数据集
    dataset = TimeSeriesDataset(noisy_windows, clean_windows)
    train_size = int(config.train_ratio * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    
    print(f"训练样本: {len(train_dataset)}, 验证样本: {len(val_dataset)}")
    
    # 4. 训练模型
    print("\n3. 训练模型...")
    model = SimpleTransformerDenoiser(config)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型总参数: {total_params:,}")
    
    trainer = SimpleTrainer(model, train_loader, val_loader, config, device)
    best_val_loss = trainer.train()
    
    print(f"\n最佳验证损失: {best_val_loss:.4f}")
    
    # 5. 加载测试数据
    print("\n4. 测试...")
    try:
        df_test = pd.read_csv(config.test_data_path)
        print(f"测试数据形状: {df_test.shape}")
    except Exception as e:
        print(f"加载测试数据失败: {e}")
        return
    
    # 检查测试集列
    test_clean_cols = [col for col in available_clean if col in df_test.columns]
    test_noisy_cols = [col for col in available_noisy if col in df_test.columns]
    
    if len(test_noisy_cols) == 0:
        print("测试集中没有噪声列，使用训练数据评估")
        test_noisy = noisy_data[:1000]  # 使用部分训练数据
        test_clean = clean_data[:1000]
    else:
        test_noisy = df_test[test_noisy_cols].values
        if len(test_clean_cols) > 0:
            test_clean = df_test[test_clean_cols].values
        else:
            test_clean = None
    
    # 6. 推理
    print("\n5. 去噪推理...")
    inference = SimpleInference('simple_transformer_denoiser.pth', device, clean_mean, clean_std)
    denoised = inference.denoise_sequence(test_noisy)
    
    # 7. 保存结果
    print("\n6. 保存结果...")
    output_data = []
    for i in range(len(denoised)):
        predicted_str = ' '.join([f"{val:.6f}" for val in denoised[i]])
        output_data.append({'Predicted_Value': predicted_str})
    
    df_output = pd.DataFrame(output_data)
    df_output.to_csv('result_simple_transformer.csv', index=False)
    print(f"预测结果已保存到: result_simple_transformer.csv")
    print(f"生成 {len(output_data)} 条预测结果")
    
    # 8. 简单评估（如果有ground truth）
    if test_clean is not None and len(test_clean) == len(denoised):
        mae = np.mean(np.abs(denoised - test_clean))
        mse = np.mean((denoised - test_clean) ** 2)
        print(f"\n评估结果:")
        print(f"  MAE: {mae:.6f}")
        print(f"  MSE: {mse:.6f}")
        
        if len(test_noisy) == len(test_clean):
            noise_mae = np.mean(np.abs(test_noisy - test_clean))
            print(f"  噪声MAE: {noise_mae:.6f}")
            print(f"  改进: {(noise_mae - mae) / noise_mae * 100:.2f}%")
    
    print("\n处理完成!")

if __name__ == "__main__":
    main()