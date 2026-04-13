import torch
from pathlib import Path
import torch.nn.functional as F
from networks import GCN, SLP, FC
from torch.distributions import Categorical


class A2C:
    def __init__(self, models, memories, cfg):
        self.gamma = cfg.gamma
        self.device = torch.device(cfg.device)
        self.entropy_coef = cfg.entropy_coef
        self.critic_loss_coef = cfg.critic_loss_coef
        self.max_grad_norm = cfg.max_grad_norm
        self.memory = memories["memory"]
        self.agent_net = models["actor-critic"].to(self.device)
        self.optimizer = torch.optim.Adam(self.agent_net.parameters(), lr=cfg.lr)

        # full connected network for encoding road network information
        self.fc = FC(hidden_dims=cfg.fc_hidden).to(self.device)
        # single layer perceptron for encoding length information of the propagation path
        self.slp = SLP(hidden_dims=cfg.slp_hidden).to(self.device)

    @torch.no_grad()
    def state_embed(self, state):
        """State embedding"""
        # encoding context information
        context_info = torch.tensor(state[:], dtype=torch.float32, device=self.device).view(
            -1, 1
        )
        state_info = self.fc(context_info).squeeze(1)
        state_info_embed = torch.mean(state_info, dim=0)
        # encoding length information
        length_info = torch.tensor(
            len(state), dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        state_len_embed = self.slp(length_info)

        state_ = torch.cat((state_info_embed, state_len_embed), dim=-1)
        return state_

    def action_choose(self, state, avail_actions=None):
        """Function for action sampling"""
        state = self.state_embed(state)
        probs, value = self.agent_net(state)

        if avail_actions is not None:
            is_valid = torch.zeros(probs.shape[-1], dtype=torch.bool, device=self.device)
            is_valid[avail_actions] = True
            mask_probs = torch.where(is_valid, probs * 1000, torch.tensor(-1e8, device=self.device))

            # normalization
            action_probs = F.softmax(mask_probs, dim=0)
        else:
            action_probs = probs
        dist = Categorical(action_probs)

        action = dist.sample()
        return dist, value, action

    @torch.no_grad()
    def predict_action(self, state, avail_actions=None):
        """For testing, without gradient calculation"""
        state = self.state_embed(state)
        probs, _ = self.agent_net(state)
        if avail_actions is not None:
            is_valid = torch.zeros(probs.shape[-1], dtype=torch.bool, device=self.device)
            is_valid[avail_actions] = True
            mask_probs = torch.where(is_valid, probs * 1000, torch.tensor(-1e8, device=self.device))
            # normalization
            action_probs = F.softmax(mask_probs, dim=0)
        else:
            action_probs = probs
        # sample the action with the highest probability
        # _, action = torch.max(action_probs, 0)
        action = Categorical(action_probs).sample()
        return action

    def compute_returns(self, next_value, rewards, dones):
        """Calculate return"""
        R = next_value
        returns = []
        for step in reversed(range(len(rewards))):
            R = rewards[step] + self.gamma * R * dones[step]
            returns.insert(0, R)
        return returns

    def update(self, next_state, entropies):
        """Update model parameters"""
        log_probs, values, rewards, dones = self.memory.sample()
        if not all(
            isinstance(item, torch.Tensor)
            for item in log_probs + values + rewards + dones
        ):
            raise ValueError("Memory contains invalid data types")

        next_state = self.state_embed(next_state)
        _, next_value = self.agent_net(next_state)
        returns = self.compute_returns(next_value, rewards, dones)

        log_probs = torch.cat(log_probs).to(self.device)
        returns = torch.cat(returns).to(self.device)
        values = torch.cat(values).to(self.device)
        entropies = torch.tensor(entropies, device=self.device)
        advantages = returns - values
        actor_loss = -(log_probs * advantages.detach()).mean()
        critic_loss = advantages.pow(2).mean()

        loss = (
            actor_loss
            + self.critic_loss_coef * critic_loss
            - self.entropy_coef * entropies.mean()
        )

        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(self.agent_net.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.memory.clear()

        return loss.item()  # Return the loss value for logging

    def save_model(self, path, suff=""):
        """Save model"""
        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save(self.agent_net.state_dict(), f"{path}/a2c{suff}.pt")

    def load_model(self, path, suff=""):
        """Load model"""
        self.agent_net.load_state_dict(torch.load(f"{path}/a2c{suff}.pt"))


class A2C_GCN:
    def __init__(self, models, memories, cfg):
        self.gamma = cfg.gamma
        self.entropy_coef = cfg.entropy_coef
        self.critic_loss_coef = cfg.critic_loss_coef
        self.device = torch.device(cfg.device)
        self.max_grad_norm = cfg.max_grad_norm
        self.memory = memories["memory"]
        self.agent_net = models["actor-critic"].to(self.device)
        self.optimizer = torch.optim.Adam(self.agent_net.parameters(), lr=cfg.lr)

        self.gcn = GCN(input_dims=cfg.gcn_input, hidden_dims=cfg.gcn_hidden).to(
            self.device
        )
        self.slp = SLP(hidden_dims=cfg.slp_hidden).to(self.device)

    def update_graph_embed(self, graph_data):
        """Encode road network information"""
        self.graph_embed = self.gcn(graph_data.x, graph_data.edge_index).detach()

    @torch.no_grad()
    def state_embed(self, state):
        """State representation"""

        indices = torch.tensor(state[:], dtype=torch.int32, device=self.device).view(
            -1, 1
        )
        state_info = self.graph_embed[indices].squeeze(1)
        state_info_embed = torch.mean(state_info, dim=0)

        length_info = torch.tensor(
            len(state), dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        state_len_embed = self.slp(length_info)

        state_ = torch.cat((state_info_embed, state_len_embed), dim=-1)
        return state_

    def action_choose(self, state, avail_actions=None):
        """Function for action sampling"""
        state = self.state_embed(state)
        probs, value = self.agent_net(state)
        if avail_actions is not None:
            is_valid = torch.zeros(probs.shape[-1], dtype=torch.bool, device=self.device)
            is_valid[avail_actions] = True
            mask_probs = torch.where(is_valid, probs * 1000, torch.tensor(-1e8, device=self.device))
            # normalization
            action_probs = F.softmax(mask_probs, dim=0)
        else:
            action_probs = probs

        dist = Categorical(action_probs)

        action = dist.sample()
        return dist, value, action

    @torch.no_grad()
    def predict_action(self, state, avail_actions=None):
        state = self.state_embed(state)
        probs, _ = self.agent_net(state)

        if avail_actions is not None:
            is_valid = torch.zeros(probs.shape[-1], dtype=torch.bool, device=self.device)
            is_valid[avail_actions] = True
            mask_probs = torch.where(is_valid, probs * 1000, torch.tensor(-1e8, device=self.device))

            # normalization
            action_probs = F.softmax(mask_probs, dim=0)
        else:
            action_probs = probs

        # _, action = torch.max(action_probs, 0)
        action = Categorical(action_probs).sample()
        return action

    def compute_returns(self, next_value, rewards, dones):
        """Calculate the cumulative reward of n-steps"""
        R = next_value
        returns = []
        for i in reversed(range(len(rewards))):
            R = rewards[i] + self.gamma * R * dones[i]
            returns.insert(0, R)
        return returns

    def update(self, next_state, entropies):
        """Update the model parameters"""
        log_probs, values, rewards, dones = self.memory.sample()
        if not all(
            isinstance(item, torch.Tensor)
            for item in log_probs + values + rewards + dones
        ):
            raise ValueError("Memory contains invalid data types")

        next_state = self.state_embed(next_state)
        _, next_value = self.agent_net(next_state)
        returns = self.compute_returns(next_value, rewards, dones)

        log_probs = torch.cat(log_probs).to(self.device)
        returns = torch.cat(returns).to(self.device)
        values = torch.cat(values).to(self.device)
        entropies = torch.tensor(entropies, device=self.device)
        advantages = returns - values
        actor_loss = -(log_probs * advantages.detach()).mean()
        critic_loss = advantages.pow(2).mean()

        loss = (
            actor_loss
            + self.critic_loss_coef * critic_loss
            - self.entropy_coef * entropies.mean()
        )

        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(self.agent_net.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.memory.clear()

        return loss.item()  # Return the loss value for logging

    def save_model(self, path, suff=""):
        """Save model"""
        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save(self.agent_net.state_dict(), f"{path}/a2c{suff}.pt")
        torch.save(self.gcn.state_dict(), f"{path}/gcn{suff}.pt")

    def load_model(self, path, suff=""):
        """Load model"""
        self.agent_net.load_state_dict(torch.load(f"{path}/a2c{suff}.pt"))
        self.gcn.load_state_dict(torch.load(f"{path}/gcn{suff}.pt"))
