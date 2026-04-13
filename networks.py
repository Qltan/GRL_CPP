import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class FC(nn.Module):
    # Encode the sequence length using FC
    def __init__(self, hidden_dims):
        super(FC, self).__init__()
        self.fc1 = nn.Linear(1, 8)
        self.fc2 = nn.Linear(8, hidden_dims)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return x


class SLP(nn.Module):
    # Encode the sequence length using SLP
    def __init__(self, hidden_dims):
        super(SLP, self).__init__()
        self.embed = nn.Linear(1, hidden_dims)

    def forward(self, x):
        x = F.relu(self.embed(x))
        return x


class GCN(nn.Module):
    def __init__(self, input_dims, hidden_dims):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(input_dims, hidden_dims)
        self.conv2 = GCNConv(hidden_dims, hidden_dims)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        return x


class ActorCritic(nn.Module):
    """A2C network"""

    def __init__(self, input_dim, output_dim, hidden_dim):
        super(ActorCritic, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        self.actor = nn.Linear(hidden_dim, output_dim)
        self.critic = nn.Linear(hidden_dim, 1)

        nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity="relu")
        nn.init.kaiming_uniform_(self.fc2.weight, nonlinearity="relu")
        nn.init.xavier_uniform_(self.actor.weight)
        nn.init.xavier_uniform_(self.critic.weight)

    def forward(self, x):
        x1 = F.relu(self.fc1(x))
        x2 = F.relu(self.fc2(x1))
        probs = F.softmax(self.actor(x2), dim=0)
        value = F.tanh(self.critic(x2))
        return probs, value
