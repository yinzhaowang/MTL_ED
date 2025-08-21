import torch
import torch.nn as nn
import torch.nn.functional as F

class Expert(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)

class Tower(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        return self.fc(x)

class DSelectKLayer(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_experts, num_tasks, k, temperature=1.0):
        super().__init__()
        self.num_experts = num_experts
        self.num_tasks = num_tasks
        self.k = k
        self.temperature = temperature
        self.experts = nn.ModuleList([
            Expert(input_dim, hidden_dim)
            for _ in range(num_experts)
        ])
        self.S = nn.Parameter(torch.zeros(num_tasks, num_experts))
        self.A = nn.Parameter(torch.zeros(num_tasks, num_experts))

    def forward(self, x):
        expert_outs = torch.stack([e(x) for e in self.experts], dim=0)
        reps = []
        for t in range(self.num_tasks):
            sel = self.S[t] / self.temperature
            sel = sel - sel.max()
            sel_w = F.softmax(sel, dim=-1).view(self.num_experts, 1, 1)
            sel_mix = (sel_w * expert_outs).sum(dim=0)
            att = self.A[t] / self.temperature
            att = att - att.max()
            att_w = F.softmax(att, dim=-1).view(self.num_experts, 1, 1)
            att_mix = (att_w * expert_outs).sum(dim=0)
            reps.append(0.5 * sel_mix + 0.5 * att_mix)
        return reps

class DSelectKModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_experts, num_tasks, k, temperature=1.0):
        super().__init__()
        self.num_tasks = num_tasks
        self.shared_layer = DSelectKLayer(
            input_dim, hidden_dim, num_experts, num_tasks, k, temperature
        )
        self.towers = nn.ModuleList([
            Tower(hidden_dim) for _ in range(num_tasks)
        ])

    def forward(self, x):
        reps = self.shared_layer(x)
        logits = torch.cat([self.towers[t](reps[t]) for t in range(self.num_tasks)], dim=1)
        return logits
