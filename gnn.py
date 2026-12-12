"""Advanced level: Graph Neural Network (GraphSAGE) to expose fraud rings.

Graph: user nodes and device nodes; an edge exists when a user transacted on a device.
Node label: 1 if the user has any fraudulent transaction. Fraud rings = many users on shared devices.

Requires: pip install torch torch-geometric
"""
import numpy as np
import pandas as pd

from config import DATA_PATH, RANDOM_STATE


def build_graph(df: pd.DataFrame):
    import torch
    from torch_geometric.data import Data

    users = df["user_id"].unique()
    devices = df["device_id"].unique()
    u_map = {u: i for i, u in enumerate(users)}
    d_map = {d: i + len(users) for i, d in enumerate(devices)}

    edges = df[["user_id", "device_id"]].drop_duplicates()
    src = edges["user_id"].map(u_map).to_numpy()
    dst = edges["device_id"].map(d_map).to_numpy()
    edge_index = torch.tensor(np.vstack([np.r_[src, dst], np.r_[dst, src]]), dtype=torch.long)

    g = df.groupby("user_id").agg(n_tx=("amount", "size"), mean_amt=("amount", "mean"),
                                  dev_risk=("device_risk_score", "mean"), ip_risk=("ip_risk_score", "mean"),
                                  fraud=("is_fraud", "max"))
    u_feat = g.loc[users, ["n_tx", "mean_amt", "dev_risk", "ip_risk"]].to_numpy(dtype=float)
    u_feat[:, :2] = np.log1p(u_feat[:, :2])
    dg = df.groupby("device_id").agg(n_users=("user_id", "nunique"), n_tx=("amount", "size"),
                                      dev_risk=("device_risk_score", "mean"), ip_risk=("ip_risk_score", "mean"))
    d_feat = dg.loc[devices, ["n_users", "n_tx", "dev_risk", "ip_risk"]].to_numpy(dtype=float)
    d_feat[:, :2] = np.log1p(d_feat[:, :2])

    x = torch.tensor(np.vstack([u_feat, d_feat]), dtype=torch.float)
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    y = torch.zeros(len(users) + len(devices), dtype=torch.long)
    y[: len(users)] = torch.tensor(g.loc[users, "fraud"].to_numpy(), dtype=torch.long)
    mask = torch.zeros_like(y, dtype=torch.bool)
    mask[: len(users)] = True
    return Data(x=x, edge_index=edge_index, y=y), mask


def main(epochs: int = 100):
    try:
        import torch
        import torch.nn.functional as F
        from sklearn.metrics import average_precision_score, roc_auc_score
        from torch_geometric.nn import SAGEConv
    except ImportError:
        print("Install torch and torch-geometric to run the GNN module.")
        return

    df = pd.read_csv(DATA_PATH).sample(60000, random_state=RANDOM_STATE)
    data, user_mask = build_graph(df)
    idx = torch.where(user_mask)[0]
    perm = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(RANDOM_STATE))]
    split = int(0.7 * len(perm))
    train_idx, test_idx = perm[:split], perm[split:]

    class SAGE(torch.nn.Module):
        def __init__(self, d_in, d_h=32):
            super().__init__()
            self.c1, self.c2 = SAGEConv(d_in, d_h), SAGEConv(d_h, 2)

        def forward(self, x, ei):
            return self.c2(F.dropout(F.relu(self.c1(x, ei)), 0.3, self.training), ei)

    model = SAGE(data.x.size(1))
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    pos = float(data.y[train_idx].sum().clamp(min=1))
    weight = torch.tensor([1.0, float(len(train_idx) - pos) / pos])
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(data.x, data.edge_index)[train_idx], data.y[train_idx], weight=weight)
        loss.backward()
        opt.step()
        if ep % 20 == 0:
            print(f"epoch {ep:3d} loss {loss.item():.4f}")
    model.eval()
    with torch.no_grad():
        p = F.softmax(model(data.x, data.edge_index), dim=1)[:, 1][test_idx].numpy()
    yt = data.y[test_idx].numpy()
    print("GNN user-level ROC-AUC:", round(roc_auc_score(yt, p), 4), "PR-AUC:", round(average_precision_score(yt, p), 4))


if __name__ == "__main__":
    main()
