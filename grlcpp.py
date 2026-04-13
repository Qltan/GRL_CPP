import heapq
import os, random
import sys, torch
import numpy as np
import pandas as pd
import networkx as nx

from networks import ActorCritic
from torch_geometric.data import Data
from utils import Config, PGReplay, Plot
from algorithms import A2C_GCN


class Environment:
    def __init__(self, cfg) -> None:
        self.data_path = os.path.join(cfg.data_path, cfg.region)
        self.time_span = cfg.span
        # The direction of congestion propagation
        # forward: along road direction
        # backward: against road direction
        self.direction = cfg.direction
        self.alpha = cfg.alpha
        self.cng_seed_ratio = cfg.cng_seed_ratio
        self.stop_threshold = cfg.stop_threshold
        self.max_timeInterval = cfg.max_timeInterval
        self.max_spaceDistance = cfg.max_spaceDistance

        self.epoch_reset()
        # Map road id to unique index
        self.road_idx_map = {}
        # Map index to road id
        self.idx_road_map = {}
        self.road_net, self.graph_data = self.gen_graph_data()
        self.neighbor_dict = self.gen_neighbors()
        # Generate training and test data
        self.cng_seeds, self.train_cngs, self.test_cngs = self.gen_cng_info()

    def gen_graph_data(self):
        """Generate the adjacency matrix and road features"""
        net_file = "road_relation.csv"
        net_file_path = os.path.join(self.data_path, net_file)
        edge_df = pd.read_csv(net_file_path, sep=",")
        # Convert pre and next columns to list type
        edge_df["backward"] = edge_df["pre"].apply(
            lambda x: eval(x) if isinstance(x, str) else x
        )
        edge_df["forward"] = edge_df["next"].apply(
            lambda x: eval(x) if isinstance(x, str) else x
        )

        road_file = "road_features.csv"
        road_file_path = os.path.join(self.data_path, road_file)
        road_df = pd.read_csv(road_file_path, sep=",")

        road_index = road_df["edge"].tolist()
        for i in range(len(road_index)):
            self.road_idx_map[road_index[i]] = i
            self.idx_road_map[i] = road_index[i]

        # An empty graph
        G = nx.DiGraph()
        # Insert nodes
        for node in set(edge_df["road_id"]):
            G.add_node(self.road_idx_map[node])
        # Insert edges
        for index, row in edge_df.iterrows():
            # Construct neighbor matrix based on the propagation direction
            os_node = row["road_id"]
            os_node = self.road_idx_map[os_node]
            for road in row[self.direction]:
                oe_node = int(road)
                oe_node = self.road_idx_map[oe_node]
                G.add_edge(os_node, oe_node)

        adj_matrix = list(G.edges)

        # Road features
        road_df = road_df[["highway", "length", "in_degree", "out_degree"]]
        graph_data = Data(
            x=torch.tensor(road_df.values, dtype=torch.float),
            edge_index=torch.tensor(adj_matrix).t().to(torch.long),
        )
        return G, graph_data

    def path_id_map(self, path):
        """Map index to road number"""
        path_edges = []
        for ind in path:
            edge_id = self.idx_road_map[ind]
            path_edges.append(edge_id)
        return path_edges

    def gen_neighbors(self):
        """Generate the multi-hop neighbors using networkx's ego_graph method."""
        neighbor_dict = {}
        for node in self.road_net.nodes:
            # Use ego_graph method to get k-hop neighbors
            ego_subgraph = nx.ego_graph(
                self.road_net, node, radius=self.max_spaceDistance
            )
            neighbors = list(ego_subgraph.nodes)
            # Exclude self node
            if node in neighbors:
                neighbors.remove(node)
            neighbor_dict[node] = neighbors
        return neighbor_dict

    def gen_cng_info(self):
        """Extract congestion information"""
        train_datas = []  # data for training
        test_datas = []  # data for test
        seg_cng_count = pd.DataFrame(self.road_net.nodes, columns=["road_id"])
        seg_cng_count["count"] = 0

        cng_path = os.path.join(self.data_path, self.time_span)
        file_list = sorted(os.listdir(cng_path))
        # 75% for training, 25% for test
        train_day_num = int(len(file_list) * 0.75)
        cur_day = 0
        for file in file_list:
            # Congestion information in each day
            temp_df = pd.read_csv(os.path.join(cng_path, file), sep=";")
            # Each road segment
            temp_df["road_id"] = temp_df["road_id"].map(self.road_idx_map)
            # Each timestep
            temp_df["timesteps"] = temp_df["timesteps"].apply(
                lambda x: [int(i) for i in x.split(",")]
            )
            day_cng = {}
            for _, row in temp_df.iterrows():
                road = row["road_id"]
                time_steps = row["timesteps"]

                start_time_step = min(time_steps)  # Get the minimum time step
                # Create time series of congestion-intensity
                data_indices = [
                    x - start_time_step for x in time_steps
                ]  # Get the distance of each time step from the minimum time step
                # With the length of the time step interval between the maximum and minimum time steps of the road segment, construct an array with a default value of -1
                scores = np.zeros(max(time_steps) + 1 - start_time_step)
                # Fill in the congestion score information for each time step
                for i in range(len(data_indices)):
                    scores[data_indices[i]] = 1
                trans_index = np.diff(
                    scores > 0.0, prepend=0, append=0
                )  # Congestion intensity scores greater than 0 will be judged as congestion, get all the indexes of time slices where congestion changes
                indices = np.concatenate(
                    (np.argwhere(trans_index == 1), np.argwhere(trans_index == -1)),
                    axis=1,
                )  # Concatenate non-congestion to congestion and congestion to non-congestion time steps, each row is the start and end index of a congestion event

                indices[:, 1] -= 1  # Advance the congestion end time by one time step
                events = indices + start_time_step
                day_cng[road] = events

            if cur_day <= train_day_num:
                seg_cng_count.loc[
                    seg_cng_count["road_id"].isin(temp_df["road_id"]), "count"
                ] += 1
                train_datas.append(day_cng)
            else:
                test_datas.append(day_cng)
            cur_day += 1
        cng_num_threshold = train_day_num * self.cng_seed_ratio
        cng_seeds = seg_cng_count.loc[
            seg_cng_count["count"] > cng_num_threshold, "road_id"
        ].tolist()

        return cng_seeds, train_datas, test_datas

    def epoch_reset(self):
        """Reset the initial state of each epoch"""
        self.cas_paths = {}  # paths expanded from each road segment
        self.pattern = nx.DiGraph()  # the propagaion pattern (graph)

    def path_state_init(self, start_node):
        """Initialize the state of each propagation path"""
        # empty sequence
        self.state = [start_node]
        # the copy of the state
        obs = self.state.copy()
        return obs

    def gen_available_actions(self, p_start, node):
        actions = self.neighbor_dict[node]
        actions = [a for a in actions if a not in self.cas_paths[p_start]]
        actions = torch.tensor(actions, dtype=torch.int64)
        return actions

    def step(self, action):
        """Execute the action and update the environment."""
        if self.model_type == "train":
            congestion = self.train_cngs
        else:
            congestion = self.test_cngs
        p_start = self.state[0]
        l_node = self.state[-1]
        jaccard_score = self.jaccard_sim(l_node, action, congestion)
        available_actions = self.gen_available_actions(p_start, action)
        if available_actions.numel() == 0 or jaccard_score <= self.stop_threshold:
            done = True
            if len(self.cas_paths[p_start]) == 1:
                reward = 0.0
            else:
                valid_link_num = 0
                path_links = []
                for e in range(1, len(self.cas_paths[p_start])):
                    node_s = self.cas_paths[p_start][e - 1]
                    node_e = self.cas_paths[p_start][e]
                    path_links.append((node_s, node_e))
                    if self.pattern.has_edge(node_s, node_e):
                        continue
                    # Temporarily add edge to check for cycles
                    self.pattern.add_edge(node_s, node_e)
                    if not nx.is_directed_acyclic_graph(self.pattern):
                        # Remove edge if it creates a cycle
                        self.pattern.remove_edge(node_s, node_e)
                        break
                    valid_link_num += 1
                valid_reward = (valid_link_num / len(path_links)) - 1
                _, correlation_reward = self.evaluate(path_links, congestion)
                reward = (
                    self.alpha * correlation_reward + (1 - self.alpha) * valid_reward
                )
        else:
            done = False
            self.state.append(action)
            self.cas_paths[p_start].append(action)
            reward = 0
        obs = self.state.copy()
        return reward, done, obs, available_actions

    def get_count(self, node_1, node_2, congestion):
        """Calculate the correlation score"""
        hit = 0
        total_e1 = 0
        total_e2 = 0
        for day_info in congestion:
            event_t1 = day_info.get(node_1)
            if event_t1 is None:
                continue
            total_e1 += event_t1.shape[0]
            event_t2 = day_info.get(node_2)
            if event_t2 is None:
                continue
            total_e2 += event_t2.shape[0]
            used_events = set()
            for e_t1 in event_t1:
                for i, e_t2 in enumerate(event_t2):
                    if i in used_events:
                        continue
                    event_td = e_t2[0] - e_t1[0]
                    if 0 <= event_td <= self.max_timeInterval:
                        hit += 1
                        used_events.add(i)
                        break
        return hit, total_e1, total_e2

    def jaccard_sim(self, node_1, node_2, congestion):
        """Calculate the jaccard score"""
        hit, total_e1, total_e2 = self.get_count(node_1, node_2, congestion)
        total = total_e1 + total_e2
        jaccard_score = hit / (total - hit) if total != 0 else 0.0
        return jaccard_score

    def evaluate(self, g_edges, congestion, K=None):
        if len(g_edges) == 0:
            return (0, 0)
        probs = []
        hits = []
        for sour, tar in g_edges:
            hit, total_e1, _ = self.get_count(sour, tar, congestion)
            prob = hit / total_e1 if total_e1 != 0 else 0.0
            avg_hit = hit / len(congestion)
            probs.append(prob)
            hits.append(avg_hit)
        if K:
            fres = []
            top_values = heapq.nlargest(K, range(len(probs)), probs.__getitem__)
            for i_k in top_values:
                fres.append(hits[i_k])
            fre = sum(fres) / K
            score_k = sum(heapq.nlargest(K, probs)) / K
        else:
            fre = sum(hits) / len(g_edges)
            score_k = sum(probs) / len(g_edges)
        return fre, score_k


class RL_Cas:
    def __init__(self, cfg) -> None:
        self.env_agent_config(cfg)

    def all_seed(self, seed=1):
        if seed == 0:
            return
        random.seed(seed)
        np.random.seed(seed)
        # config for CPU
        torch.manual_seed(seed)
        # config for GPU
        torch.cuda.manual_seed(seed)
        # config for python scripts
        os.environ["PYTHONHASHSEED"] = str(seed)
        # config for cudnn
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.enabled = False

    def env_agent_config(self, cfg):
        # Environment
        self.env = Environment(cfg)
        self.all_seed(seed=cfg.seed)
        # state embedding
        state_dim = cfg.gcn_hidden + cfg.slp_hidden
        action_dim = self.env.road_net.number_of_nodes()
        setattr(cfg, "state_dim", state_dim)
        setattr(cfg, "action_dim", action_dim)
        setattr(cfg, "gcn_input", 4)  # Number of features for each node
        models = {
            "actor-critic": ActorCritic(
                state_dim, action_dim, hidden_dim=cfg.hidden_dim
            ),
        }
        memories = {"memory": PGReplay()}
        self.agent = A2C_GCN(models, memories, cfg)
        self.agent.update_graph_embed(self.env.graph_data)

    def train_interaction(self, n_steps=None):
        epoch_reward = 0
        for cng_seed in self.env.cng_seeds:
            self.env.cas_paths[cng_seed] = [cng_seed]
            state = self.env.path_state_init(cng_seed)
            available_actions = self.env.gen_available_actions(cng_seed, state[-1])
            if available_actions.numel() == 0:
                continue
            path_reward = 0
            while True:
                entropies = []
                termination = False
                for _ in range(n_steps):
                    # action choose
                    dist, value, action = self.agent.action_choose(
                        state, available_actions
                    )
                    # action execution
                    reward, done, next_state, available_actions = self.env.step(
                        action.item()
                    )
                    path_reward += reward
                    log_prob = dist.log_prob(action).unsqueeze(0).to(cfg.device)
                    entropies.append(dist.entropy())
                    reward = (
                        torch.tensor(reward, dtype=torch.float32)
                        .unsqueeze(0)
                        .to(cfg.device)
                    )
                    end = (
                        torch.tensor(1 - done, dtype=torch.float32)
                        .unsqueeze(0)
                        .to(cfg.device)
                    )
                    self.agent.memory.push(
                        (log_prob, value, reward, end)
                    )  # store transition
                    if done:
                        termination = True
                        break
                    state = next_state
                self.agent.update(next_state, entropies)
                if termination:
                    break
            epoch_reward += path_reward
        return epoch_reward

    def test_interaction(self):
        epoch_reward = 0
        for cng_seed in self.env.cng_seeds:
            self.env.cas_paths[cng_seed] = [cng_seed]
            state = self.env.path_state_init(cng_seed)
            available_actions = self.env.gen_available_actions(cng_seed, state[-1])
            if available_actions.numel() == 0:
                continue
            path_reward = 0
            while True:
                action = self.agent.predict_action(state, available_actions)
                reward, done, next_state, available_actions = self.env.step(
                    action.item()
                )
                path_reward += reward
                if done:
                    break
                state = next_state
            epoch_reward += path_reward
        return epoch_reward

    def train(self, cfg):
        rewards = []
        best_reward = -1e6
        self.env.model_type = "train"
        log_file = "LOG_train_" + "_".join(cfg.hyper_parameters) + "_grlcpp.txt"
        out_writer = open(os.path.join(cfg.result_path, log_file), "w+")

        for epoch in range(cfg.train_eps):
            self.env.epoch_reset()
            epoch_reward = self.train_interaction(cfg.n_steps)
            rewards.append(epoch_reward)
            print(
                f"Epoch: {epoch + 1: 03d}, Reward: {epoch_reward: .4f}, Edges: {self.env.pattern.number_of_edges(): 03d}"
            )
            out_writer.write(
                f"Epoch: {epoch + 1: 03d}, Reward: {epoch_reward: .4f}, Edges: {self.env.pattern.number_of_edges(): 03d}\n"
            )
            out_writer.flush()
            if epoch_reward > best_reward:
                best_reward = epoch_reward
                save_path = os.path.join(cfg.model_path, "_".join(cfg.hyper_parameters))
                self.agent.save_model(save_path, suff="_grlcpp")
        out_writer.close()
        fre, scores = self.env.evaluate(
            self.env.pattern.edges(),
            self.env.train_cngs,
            cfg.K,
        )
        print(
            f"Number of edges in the generated pattern is {len(self.env.pattern.edges()): 02d}"
        )
        print(
            f"Score of the generated pattern is {scores: .4f}, frequency is {fre: .2f}"
        )
        return rewards

    def test(self, cfg):
        self.env.epoch_reset()
        self.env.model_type = "test"
        log_file = "LOG_test_" + "_".join(cfg.hyper_parameters) + "_grlcpp.txt"
        out_writer = open(os.path.join(cfg.result_path, log_file), "w+")
        checkpoint_path = os.path.join(cfg.model_path, "_".join(cfg.hyper_parameters))
        self.agent.load_model(checkpoint_path, suff="_grlcpp")
        _ = self.test_interaction()
        for cng_seed in self.env.cng_seeds:
            if len(self.env.cas_paths[cng_seed]) > 1:
                e_start = self.env.idx_road_map[cng_seed]
                path = self.env.path_id_map(self.env.cas_paths[cng_seed])
                out_writer.write(f"cng_start: {e_start}, path: {path}, \n")
                out_writer.flush()
        fre, scores = self.env.evaluate(
            self.env.pattern.edges(),
            self.env.test_cngs,
            cfg.K,
        )
        print(
            f"Number of edges in the generated pattern is {len(self.env.pattern.edges()): 02d}"
        )
        print(
            f"Score of the generated pattern is {scores: .4f}, frequency is {fre: .2f}"
        )
        out_writer.write(
            f"Number of edges in the generated pattern is {len(self.env.pattern.edges()): 02d}\n"
        )
        out_writer.write(
            f"Score of the generated pattern is {scores: .4f}, frequency is {fre: .2f}\n"
        )
        out_writer.flush()
        out_writer.close()


if __name__ == "__main__":
    cfg = Config()
    if not os.path.exists(cfg.data_path):
        print(f"path of the data: {cfg.data_path}")
        print("data missing!!!")
        sys.exit()

    cfg.region = "xian"
    cfg.span = "morning"
    cfg.direction = "forward"
    cfg.max_spaceDistance = 3
    cfg.max_timeInterval = 7
    cfg.alpha = 0.8
    cfg.stop_threshold = 0.1

    data_info = [
        cfg.direction,
        cfg.region,
        cfg.span,
    ]

    # Key hyper-parameters
    hyper_parameters = [
        str(cfg.max_spaceDistance),
        str(cfg.max_timeInterval),
        str(cfg.alpha),
        str(cfg.stop_threshold),
    ]
    print("\nParameters: " + ", ".join(data_info) + ", " + ", ".join(hyper_parameters))
    setattr(cfg, "hyper_parameters", hyper_parameters)
    cfg.set_model_path()
    cfg.set_result_path()
    if not os.path.exists(cfg.model_path):
        os.makedirs(cfg.model_path)
    if not os.path.exists(cfg.result_path):
        os.makedirs(cfg.result_path)
    model = RL_Cas(cfg)

    rewards = model.train(cfg)
    plot = Plot()
    plot.plot_rewards(rewards, cfg, suff="_grlcpp")

    model.test(cfg)
