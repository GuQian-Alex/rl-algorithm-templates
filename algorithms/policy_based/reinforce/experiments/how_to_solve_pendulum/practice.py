import torch.nn as nn



layers = [nn.Linear(2,32)]
network = nn.Sequential(*layers)
print(network)