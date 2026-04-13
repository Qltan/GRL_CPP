import os
import torch
import matplotlib.pyplot as plt

from collections import deque


class Config:
    """Global parameter setting"""

    def __init__(self) -> None:
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )  # gpu or cpu

        ### Basic parameters of the model
        self.algo_name = "GRL_CPP"  # name
        self.region = "kk_synthetic"  # dataset
        self.span = "morning"  # time span
        self.direction = "forward"  # propagation direction
        self.max_spaceDistance = 1  # the maximum spatial distance
        self.max_timeInterval = 1  # the maximum temporal distance
        self.K = 500  # the maximum number of correction links in the congestion propagation graph

        self.seed = 1  # seed
        self.train_eps = 500  # the number of epoches
        self.gamma = 0.99  # the reward discount factor
        self.lr = 0.0005  # learning rate
        self.hidden_dim = 8 * 4  # hidden size
        self.cng_seed_ratio = (
            0  # the proportion of road sections involved in the propagation
        )
        self.max_grad_norm = 2.0  # the gradient clipping threshold
        self.alpha = 0.8
        self.stop_threshold = 0.1
        self.repeat_cng = 'm'  # multiple congestion events
        # self.repeat_cng = 's'  # single congestion events

        ### Embedding related parameters
        self.gcn_hidden = 6  # hidden size of GCN
        self.fc_hidden = 6  # hidden size of FC
        self.slp_hidden = 2  # hidden size of SLP

        ### parameters of AC
        self.n_steps = 5  # TD(lamda)
        self.critic_loss_coef = 0.5
        self.entropy_coef = 0.001

        ### data path
        self.basic_path = os.getcwd()
        # self.basic_path = os.path.dirname(self.basic_path)
        self.data_path = os.path.join(self.basic_path, "data")
        if "synthetic" in self.region:
            self.set_syn_model_path()
            self.set_syn_result_path()
        else:
            self.set_model_path()
            self.set_result_path()
        

    # path to store model
    def set_model_path(self):
        self.model_path = os.path.join(
            self.basic_path, "models", self.region, self.span, self.direction
        )

    # path to store result
    def set_result_path(self):
        self.result_path = os.path.join(
            self.basic_path, "results", self.region, self.span, self.direction
        )

        # path to store model
    def set_syn_model_path(self):
        self.model_path = os.path.join(
            self.basic_path, "models", self.region
        )

    # path to store result
    def set_syn_result_path(self):
        self.result_path = os.path.join(
            self.basic_path, "results", self.region
        )


class PGReplay:
    """replay buffer in AC"""

    def __init__(self):
        self.buffer = deque()

    def push(self, transitions):
        self.buffer.append(transitions)

    def sample(self):
        batch = list(self.buffer)
        return zip(*batch)

    def clear(self):
        self.buffer.clear()


class Plot:
    def __init__(self) -> None:
        pass

    def smooth(self, data, weight=0.9):
        last = data[0]
        smoothed = []
        for point in data:
            smoothed_val = last * weight + (1 - weight) * point
            smoothed.append(smoothed_val)
            last = smoothed_val
        return smoothed

    def plot_rewards(self, rewards, cfg, suff="", tag="train"):
        plt.figure()
        plt.title(f"{tag}ing curve of {cfg.algo_name}")
        plt.xlabel("episodes")
        plt.plot(rewards, label="rewards")
        plt.plot(self.smooth(rewards), label="smoothed")
        plt.legend()
        plot_name = "_".join(cfg.hyper_parameters) + suff + ".png"
        plt.savefig(os.path.join(cfg.result_path, plot_name))
        # plt.show()
        plt.close()
