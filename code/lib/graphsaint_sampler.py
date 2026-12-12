"""GraphSAINT's random-walk sampler and its normalization coefficients.

WHY THIS FILE EXISTS AT ALL. trojansaint.py built PyG's
GraphSAINTRandomWalkSampler inside a bare `try/except`, and PyG's version of it
requires `torch-sparse`, which is not installed and does not build against
torch 2.13 on this machine. The constructor therefore raised ImportError on
every call, the except swallowed it, `loader` became None, and training fell
back to full-batch gradient descent.

So the reproduction had been running GraphSAGE with no GraphSAINT at all --
without the sampler and without the normalization coefficients of Algorithm 1,
which is the component the method is named after. Nothing warned, because a
silent fallback looks exactly like a fast path.

This implements the sampler directly, from the GraphSAINT paper and PyG's
reference implementation, in numpy. No torch-sparse.

  sampling      pick batch_size / walk_length roots uniformly, walk
                walk_length steps from each, take the induced subgraph on the
                visited nodes
  normalization Algorithm 1. A node the walk visits often is over-represented
                in the minibatch, so its loss term is scaled down by
                num_samples / node_count / N, which is PyG's formula and makes
                the minibatch estimator unbiased. Estimated over
                sample_coverage * N sampled subgraphs before training starts.

The coefficients are what the paper's Alg. 1 is; without them the sampler is
just a subgraph generator and the estimator is biased towards the dense parts
of the graph, which for these netlists is the host.
"""
import numpy as np
import torch
from torch_geometric.data import Data


class RandomWalkSampler:
    """GraphSAINT random-walk sampling with loss normalization.

    Yields `num_steps` subgraphs per epoch. Each carries `node_norm`, the
    per-node loss coefficient, when `sample_coverage > 0`.
    """

    def __init__(self, data, batch_size, walk_length, num_steps,
                 sample_coverage=50, seed=0):
        self.data = data
        self.N = int(data.num_nodes)
        self.batch_size = int(batch_size)
        self.walk_length = max(int(walk_length), 1)
        self.num_steps = int(num_steps)
        self.rng = np.random.default_rng(seed)

        ei = data.edge_index.numpy()
        # CSR over the undirected graph, so a walk can leave a sink
        order = np.argsort(ei[0], kind='stable')
        self.col = ei[1][order].astype(np.int64)
        counts = np.bincount(ei[0], minlength=self.N)
        self.ptr = np.zeros(self.N + 1, dtype=np.int64)
        np.cumsum(counts, out=self.ptr[1:])

        self.node_norm = None
        if sample_coverage > 0:
            self.node_norm = self._norm(sample_coverage)

    def _walk(self):
        roots = self.rng.integers(0, self.N,
                                  size=max(self.batch_size //
                                           self.walk_length, 1))
        cur = roots.copy()
        seen = [roots]
        for _ in range(self.walk_length):
            deg = self.ptr[cur + 1] - self.ptr[cur]
            nxt = cur.copy()
            live = deg > 0
            if live.any():
                pick = self.ptr[cur[live]] + \
                    (self.rng.random(int(live.sum())) * deg[live]).astype(np.int64)
                nxt[live] = self.col[pick]
            cur = nxt
            seen.append(cur)
        return np.unique(np.concatenate(seen))

    def _norm(self, sample_coverage):
        """Algorithm 1's coefficients, estimated the way PyG estimates them."""
        target = sample_coverage * self.N
        node_count = np.zeros(self.N)
        done = 0
        n_samples = 0
        while done < target:
            idx = self._walk()
            node_count[idx] += 1
            done += len(idx)
            n_samples += 1
        node_count[node_count == 0] = 0.1
        return torch.tensor(n_samples / node_count / self.N,
                            dtype=torch.float)

    def __len__(self):
        return self.num_steps

    def __iter__(self):
        x, y, ei = self.data.x, self.data.y, self.data.edge_index
        eia = ei.numpy()
        for _ in range(self.num_steps):
            idx = self._walk()
            keep = np.full(self.N, -1, dtype=np.int64)
            keep[idx] = np.arange(len(idx))
            m = (keep[eia[0]] >= 0) & (keep[eia[1]] >= 0)
            sub_ei = np.vstack([keep[eia[0][m]], keep[eia[1][m]]])
            t = torch.from_numpy(idx)
            d = Data(x=x[t], y=y[t],
                     edge_index=torch.from_numpy(sub_ei).long())
            if self.node_norm is not None:
                d.node_norm = self.node_norm[t]
            yield d
