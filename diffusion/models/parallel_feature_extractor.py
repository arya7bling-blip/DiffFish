import torch
import torch.nn as nn
import torch.nn.functional as F

class LightweightFeatureExtractor(nn.Module):
    """
    轻量化特征提取模块
    使用更小的网络结构，输出与YOLOX兼容的特征
    """
    
    def __init__(self, input_channels=3, feature_dim=256):
        super().__init__()
        
        # 轻量化骨干网络 - 设计为输出与YOLOX兼容的尺寸
        self.backbone = nn.Sequential(
            # 第一层: 64通道, 下采样2倍
            nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),  # 再下采样2倍，总共4倍
            
            # 第二层: 128通道, 下采样2倍
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # 第三层: 256通道, 下采样2倍
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # 第四层: 512通道, 下采样2倍
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        
        self.backbone_channels = 512

class ParallelFeatureExtractor(nn.Module):
    """
    并行特征提取模块
    与YOLOX骨干网络并行，提供增强的特征表示
    """
    
    def __init__(self, 
                 backbone_type="lightweight",
                 feature_dim=256,
                 use_attention=True,
                 use_temporal=False):
        super().__init__()
        
        self.backbone_type = backbone_type
        self.feature_dim = feature_dim
        self.use_attention = use_attention
        self.use_temporal = use_temporal
        
        # 选择骨干网络
        if backbone_type == "lightweight":
            self.backbone = LightweightFeatureExtractor(feature_dim=feature_dim)
            backbone_channels = self.backbone.backbone_channels
        else:
            raise ValueError(f"Unsupported backbone: {backbone_type}")
        
        # 多尺度特征提取
        self.multi_scale_extractor = MultiScaleFeatureExtractor(
            backbone_channels, 
            feature_dim
        )
        
        # 注意力机制
        if use_attention:
            self.attention = SpatialAttention(feature_dim)
        
        # 时序特征融合 (如果启用)
        if use_temporal:
            self.temporal_fusion = TemporalFusion(feature_dim)
        
        # 特征增强层
        self.feature_enhancement = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1),
                nn.BatchNorm2d(feature_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1),
                nn.BatchNorm2d(feature_dim),
                nn.ReLU(inplace=True)
            ) for _ in range(3)  # 三个层级
        ])
        
        # 输出投影层
        self.output_projection = nn.ModuleList([
            nn.Conv2d(feature_dim, feature_dim, kernel_size=1)
            for _ in range(3)
        ])
        
    def forward(self, x, prev_features=None):
        """
        Args:
            x: 输入图像 [B, C, H, W]
            prev_features: 前一帧特征 (可选，用于时序融合)
        Returns:
            enhanced_features: 增强的特征列表 [P3, P4, P5]
        """
        # 1. 骨干网络特征提取
        backbone_features = self.backbone.backbone(x)
        
        # 2. 多尺度特征提取
        multi_scale_features = self.multi_scale_extractor(backbone_features)
        
        # 3. 处理每个尺度的特征
        enhanced_features = []
        for i, (features, enhancement, projection) in enumerate(
            zip(multi_scale_features, self.feature_enhancement, self.output_projection)
        ):
            # 注意力机制
            if self.use_attention:
                attention_weights = self.attention(features)
                features = features * attention_weights
            
            # 时序特征融合
            if self.use_temporal and prev_features is not None and i < len(prev_features):
                features = self.temporal_fusion(features, prev_features[i])
            
            # 特征增强
            enhanced = enhancement(features)
            
            # 残差连接
            enhanced = enhanced + features
            
            # 输出投影
            output = projection(enhanced)
            enhanced_features.append(output)
        
        return enhanced_features


class MultiScaleFeatureExtractor(nn.Module):
    """多尺度特征提取器"""
    
    def __init__(self, input_channels, output_channels):
        super().__init__()
        
        self.input_channels = input_channels
        self.output_channels = output_channels
        
        # 特征降维
        self.feature_reduction = nn.Sequential(
            nn.Conv2d(input_channels, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, output_channels, kernel_size=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True)
        )
        
        # 多尺度特征生成 (对应YOLOX的P3, P4, P5)
        # YOLOX输出: [pan_out2(1/8), pan_out1(1/16), pan_out0(1/32)]
        # 我们的轻量化骨干网络输出是1/32尺度，需要上采样到对应尺度
        self.scale_adapters = nn.ModuleList([
            # P3 (1/8) - 上采样4倍
            nn.Sequential(
                nn.ConvTranspose2d(output_channels, output_channels, 
                                 kernel_size=4, stride=4),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True)
            ),
            # P4 (1/16) - 上采样2倍
            nn.Sequential(
                nn.ConvTranspose2d(output_channels, output_channels, 
                                 kernel_size=2, stride=2),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True)
            ),
            # P5 (1/32) - 保持原始尺寸
            nn.Identity(),
        ])
    
    def forward(self, x):
        # 基础特征提取
        features = self.feature_reduction(x)
        
        # 生成多尺度特征
        multi_scale_features = []
        for adapter in self.scale_adapters:
            scaled_features = adapter(features)
            multi_scale_features.append(scaled_features)
        
        return multi_scale_features


class SpatialAttention(nn.Module):
    """空间注意力机制"""
    
    def __init__(self, channels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // 8, kernel_size=1),  # 减少通道数
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, channels, kernel_size=1)
        )
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        attention = self.sigmoid(avg_out + max_out)
        return attention


class TemporalFusion(nn.Module):
    """时序特征融合模块"""
    
    def __init__(self, feature_dim):
        super().__init__()
        self.feature_dim = feature_dim
        
        # 轻量化时序注意力
        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=4,  # 减少头数
            batch_first=True
        )
        
        # 特征融合
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(feature_dim * 2, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, current_features, prev_features):
        """
        Args:
            current_features: 当前帧特征 [B, C, H, W]
            prev_features: 前一帧特征 [B, C, H, W]
        """
        B, C, H, W = current_features.shape
        
        # 重塑为序列形式
        current_seq = current_features.view(B, C, H*W).transpose(1, 2)  # [B, H*W, C]
        prev_seq = prev_features.view(B, C, H*W).transpose(1, 2)  # [B, H*W, C]
        
        # 时序注意力
        attended_features, _ = self.temporal_attention(
            current_seq, prev_seq, prev_seq
        )
        
        # 重塑回空间形式
        attended_features = attended_features.transpose(1, 2).view(B, C, H, W)
        
        # 特征融合
        fused_features = torch.cat([current_features, attended_features], dim=1)
        output_features = self.fusion_conv(fused_features)
        
        return output_features


class FeatureFusionModule(nn.Module):
    """特征融合模块 - 将并行特征与YOLOX特征融合"""
    
    def __init__(self, yolox_channels, parallel_channels, fusion_channels):
        super().__init__()
        
        self.yolox_channels = yolox_channels
        self.parallel_channels = parallel_channels
        self.fusion_channels = fusion_channels
        
        # 特征适配层
        self.yolox_adapter = nn.ModuleList([
            nn.Conv2d(ch, fusion_channels, kernel_size=1)
            for ch in yolox_channels
        ])
        
        self.parallel_adapter = nn.ModuleList([
            nn.Conv2d(parallel_channels, fusion_channels, kernel_size=1)
            for _ in range(3)
        ])
        
        # 融合层
        self.fusion_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(fusion_channels * 2, fusion_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(fusion_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(fusion_channels, fusion_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(fusion_channels),
                nn.ReLU(inplace=True)
            ) for _ in range(3)
        ])
    
    def forward(self, yolox_features, parallel_features):
        """
        Args:
            yolox_features: YOLOX特征 [dark3, dark4, dark5]
            parallel_features: 并行特征 [P3, P4, P5]
        Returns:
            fused_features: 融合后的特征
        """
        fused_features = []
        
        for i, (yolox_feat, parallel_feat, yolox_adapter, parallel_adapter, fusion_layer) in enumerate(
            zip(yolox_features, parallel_features, self.yolox_adapter, self.parallel_adapter, self.fusion_layers)
        ):
            # 特征适配
            yolox_adapted = yolox_adapter(yolox_feat)
            parallel_adapted = parallel_adapter(parallel_feat)
            
            # 特征融合
            combined = torch.cat([yolox_adapted, parallel_adapted], dim=1)
            fused = fusion_layer(combined)
            
            fused_features.append(fused)
        
        return fused_features


class EnhancedDiffusionNet(nn.Module):
    """
    增强的DiffusionNet - 集成并行特征提取
    """
    
    def __init__(self, backbone=None, head=None, parallel_extractor=None, act="silu"):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.parallel_extractor = parallel_extractor
        self.projs = nn.ModuleList()
        
        # 特征融合模块
        if parallel_extractor is not None:
            # 正确获取YOLOX的特征通道数
            yolox_channels = [int(ch * head.width) for ch in backbone.in_channels]
            parallel_channels = parallel_extractor.feature_dim
            fusion_channels = 256  # 融合后的通道数
            
            self.feature_fusion = FeatureFusionModule(
                yolox_channels, parallel_channels, fusion_channels
            )
            
            # 更新投影层以适配融合后的特征
            for i in range(len(yolox_channels)):
                self.projs.append(
                    nn.Conv2d(
                        fusion_channels,
                        head.hidden_dim,
                        kernel_size=1,
                        stride=1
                    )
                )
        else:
            # 原始投影层
            in_channels = backbone.in_channels
            for i in range(len(in_channels)):
                self.projs.append(
                    nn.Conv2d(
                        int(in_channels[i] * head.width),
                        int(head.hidden_dim),
                        kernel_size=1,
                        stride=1,
                    )
                )

    def forward(self, x, targets=(None, None), random_flip=False, input_size=None):
        pre_imgs, cur_imgs = x
        pre_targets, cur_targets = targets
        mate_info = (pre_imgs.shape, pre_imgs.device, pre_imgs.dtype)
        bs, _, _, _ = mate_info[0]
        
        if cur_imgs is None:
            x_input = pre_imgs
        else:
            x_input = torch.cat([pre_imgs, cur_imgs], dim=0)

        # YOLOX特征提取
        fpn_outs = self.backbone(x_input)
        
        # 并行特征提取
        if self.parallel_extractor is not None:
            parallel_features = self.parallel_extractor(x_input)
            
            # 特征融合
            fused_features = self.feature_fusion(fpn_outs, parallel_features)
            
            # 使用融合后的特征
            fpn_outs = fused_features
        
        flip_mode = False
        if random_flip and torch.randn((1, 1))[0] > 0.5:
            flip_mode = True
        
        pre_features, cur_features = [], []

        for proj, x_out in zip(self.projs, fpn_outs):
            l_feat = proj(x_out)
            if cur_imgs is None:
                pre_features.append(l_feat)
                if flip_mode:
                    cur_features.append(torch.flip(l_feat, dims=[3]))
                else:
                    cur_features.append(l_feat.clone())
            else:
                pre_l_feat, cur_l_feat = l_feat.split(bs, dim=0)
                pre_features.append(pre_l_feat)
                cur_features.append(cur_l_feat)

        features = (pre_features, cur_features)

        if self.training:
            assert pre_targets is not None
            if cur_targets is None:
                cur_targets = pre_targets.clone()
                if flip_mode:
                    nlabels = (cur_targets.sum(-1) > 0).sum(-1)
                    for idx, nlabel in enumerate(nlabels):
                        cur_targets[idx, :nlabel, 1] = input_size[1] - cur_targets[idx, :nlabel, 1]
            loss_dict = self.head(
                features, mate_info, targets=torch.cat([pre_targets, cur_targets], dim=0))
            if 'total_loss' not in loss_dict:
                loss_dict['total_loss'] = sum(loss_dict.values())
            outputs = loss_dict
            return outputs
        else:
            outputs = self.head(features, mate_info, targets=pre_targets)

        return outputs 