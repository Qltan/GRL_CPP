## Graph Reinforcement Learning-based Congestion Propagation Pattern Mining (GRL_CPP)
Mining Congestion Propagation Patterns in Urban Road Networks: A Reinforcement Learning Method

## Data Description
edge, highway, length, in_degree, out_degree   road_features.csv  
road_id, upstream_neighbors, downstream_neighbors  road_relation.csv  
road_id, congestion_timesteps  region/time_span/XXXX-XX-XX.csv  

## Requirement
- matplotlib==3.8.4  
- networkx==3.3  
- numpy==2.2.1
- pandas==2.2.3
- torch==2.2.2
- torch_geometric==2.6.1

## RUN
python grlcpp.py
