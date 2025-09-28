
import torch
import torch.nn as nn
import torch.nn.functional as F

class Generator(nn.Module):
    def __init__(self, num_points=648, z_dim=128):
        super().__init__()
        self.num_points = num_points
        self.fc1 = nn.Linear(z_dim, 512)
        self.fc2 = nn.Linear(512, 1024)
        self.fc3 = nn.Linear(1024, 2048)
        self.fc4 = nn.Linear(2048, num_points * 3)
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(1024)
        self.bn3 = nn.BatchNorm1d(2048)
    def forward(self, z):
        x = F.relu(self.bn1(self.fc1(z)))
        x = F.relu(self.bn2(self.fc2(x)))
        x = F.relu(self.bn3(self.fc3(x)))
        x = torch.tanh(self.fc4(x))
        x = x.view(-1, self.num_points, 3)
        return x

class Critic(nn.Module):
    def __init__(self, input_dim=3):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Conv1d(input_dim, 64, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(64, 128, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(128, 256, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc = nn.Sequential(
            nn.Linear(256, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, 1),
        )
    def forward(self, pts):
        x = pts.transpose(1, 2)
        x = self.mlp1(x)
        x = torch.max(x, dim=2)[0]
        s = self.fc(x)
        return s
