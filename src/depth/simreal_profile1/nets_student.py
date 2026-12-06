import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class SmallMLPFusion(nn.Module):
    def __init__(self, feat_dim=32, z_dim=64, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(3 * feat_dim), nn.Linear(3 * feat_dim, hidden_dim),
            nn.ReLU(inplace=True), nn.Linear(hidden_dim, z_dim), nn.ReLU(inplace=True))

    def forward(self, depth_feat, lidar_feat, prop_feat):
        return self.net(torch.cat((depth_feat, lidar_feat, prop_feat), dim=1))


class StudentFusion(nn.Module):
    def __init__(self, z_dim=64, feat_dim=32, lidar_size=180, prop_size=4):
        super().__init__()
        self.depth_cnn = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
            nn.Linear(16 * 2 * 2, feat_dim), nn.ReLU(inplace=True))
        self.lidar_mlp = nn.Sequential(nn.Linear(lidar_size, feat_dim), nn.ReLU(inplace=True))
        self.prop_mlp = nn.Sequential(nn.Linear(prop_size, feat_dim), nn.ReLU(inplace=True))
        self.fuse = SmallMLPFusion(feat_dim, z_dim)

    def forward(self, depth, lidar, prop):
        fd = self.depth_cnn(depth)
        fl, fp = self.lidar_mlp(lidar), self.prop_mlp(prop)
        return self.fuse(fd, fl, fp), fd, fl, fp


class StudentExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, student_ckpt, features_dim=64):
        ckpt = torch.load(student_ckpt, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        z_dim = int(ckpt.get("z_dim", features_dim)) if isinstance(ckpt, dict) else features_dim
        feat_dim = int(ckpt.get("feat_dim", 32)) if isinstance(ckpt, dict) else 32
        super().__init__(observation_space, z_dim)
        self.student = StudentFusion(z_dim, feat_dim,
            observation_space["lidar"].shape[0], observation_space["prop"].shape[0])
        self.student.load_state_dict(state, strict=True)
        self.student.eval()
        for p in self.student.parameters():
            p.requires_grad = False

    def forward(self, obs):
        return self.student(obs["depth"], obs["lidar"], obs["prop"])[0]


class MultiModalExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=64):
        super().__init__(observation_space, features_dim)
        self.student = StudentFusion(features_dim, 32,
            observation_space["lidar"].shape[0], observation_space["prop"].shape[0])

    def forward(self, obs):
        return self.student(obs["depth"], obs["lidar"], obs["prop"])[0]
