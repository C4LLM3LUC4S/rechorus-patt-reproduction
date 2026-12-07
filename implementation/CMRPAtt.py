"""CMR-PAtt: Contracted Multi-Order, Variance-Stabilized & Debiased Probabilistic Attention.

Extends PAtt (Liu et al., KDD 2024) along four coupled axes while adding only 2 scalar parameters:
1. Exact O(T^3) algebraic contraction of 3-DPP marginal probabilities via G = L^2,
   eliminating combinatorial C(T,3) determinant enumeration and Monte Carlo triple sampling.
2. Sublinear pair-count scaling, bounded learnable temporal lag decay, and L2 unit-row
   normalization that preserve non-competitive exponential gating on short sequences while
   maintaining O(1) context variance on long sequences.
3. Target-relative position indexing and scalar-gated dual-horizon sequence readout that
   adaptively balances immediate transition state with long-term sequence preference.
4. Train-history false-negative masking and Log-Q sampling-bias-corrected in-batch contrastive
   ranking combined with pairwise BPR, resolving single-negative gradient vanishing without
   extra forward passes or external data.
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from models.BaseModel import SequentialModel


class FastSequentialDataset(SequentialModel.Dataset):
    """Vectorized sequence batching bitwise-equivalent to SequentialModel.Dataset."""

    def __init__(self, model, corpus, phase):
        super().__init__(model, corpus, phase)
        n = len(self)
        hmax = self.model.history_max
        self._user_ids = np.asarray(self.data['user_id'], dtype=np.int64)
        self._target_items = np.asarray(self.data['item_id'], dtype=np.int64)
        self._his_items = np.zeros((n, hmax), dtype=np.int64)
        self._lengths = np.zeros(n, dtype=np.int64)
        positions = self.data['position']
        user_his = self.corpus.user_his
        for i in range(n):
            u = int(self._user_ids[i])
            pos = int(positions[i])
            seq = user_his[u][max(0, pos - hmax):pos]
            length = len(seq)
            self._lengths[i] = length
            if length > 0:
                self._his_items[i, :length] = [x[0] for x in seq]
        if self.phase != 'train' and not self.model.test_all:
            self._eval_neg = np.asarray(self.data['neg_items'], dtype=np.int64)
        else:
            self._eval_neg = None

    def prepare(self):
        pass

    def __getitem__(self, index: int):
        return index

    def collate_batch(self, indices):
        idx = np.asarray(indices, dtype=np.int64)
        lens = self._lengths[idx]
        max_l = int(lens.max()) if len(lens) > 0 else 1
        his = torch.from_numpy(self._his_items[idx, :max_l])
        u_ids = torch.from_numpy(self._user_ids[idx])
        targets = self._target_items[idx, None]
        if self.phase == 'train':
            negs = self.data['neg_items'][idx]
        elif self.model.test_all:
            negs = np.broadcast_to(
                np.arange(1, self.corpus.n_items, dtype=np.int64),
                (len(idx), self.corpus.n_items - 1),
            )
        else:
            negs = self._eval_neg[idx]
        item_ids = torch.from_numpy(np.concatenate([targets, negs], axis=1).astype(np.int64))
        batch = {
            'user_id': u_ids,
            'item_id': item_ids,
            'history_items': his,
            'lengths': torch.from_numpy(lens),
            'batch_size': len(idx),
            'phase': self.phase,
        }
        if self.phase == 'train':
            batch['target_id'] = torch.from_numpy(self._target_items[idx])
        return batch


def multi_order_dpp_probabilities(sampler, valid, order_mix=0.5):
    """Compute exact 2-DPP and algebraically contracted 3-DPP marginal pair probabilities."""
    x = sampler * valid.unsqueeze(-1)
    L = x @ x.transpose(-1, -2)
    tiny = torch.finfo(x.dtype).tiny
    tr = L.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(tiny)
    L = L / tr[:, None, None]

    diagL = L.diagonal(dim1=-2, dim2=-1)
    M2 = (diagL[:, :, None] * diagL[:, None, :] - L.square()).clamp_min(0.0)
    size = x.shape[1]
    eye = torch.eye(size, dtype=torch.bool, device=x.device)[None, :, :]
    pairs = valid[:, :, None] & valid[:, None, :] & (~eye)
    M2 = M2 * pairs

    Z2 = M2.triu(diagonal=1).sum((-2, -1))
    count2 = pairs.triu(diagonal=1).sum((-2, -1)).clamp_min(1)
    uniform = pairs.to(x.dtype) / count2[:, None, None]
    P2 = torch.where((Z2 > tiny)[:, None, None], M2 / Z2.clamp_min(tiny)[:, None, None], uniform)

    if order_mix <= 0.0:
        return P2

    G = L @ L
    diagG = G.diagonal(dim1=-2, dim2=-1)
    tr_norm = diagL.sum(-1)[:, None, None]
    M3 = (
        M2 * tr_norm
        - diagL[:, :, None] * diagG[:, None, :]
        - diagL[:, None, :] * diagG[:, :, None]
        + 2.0 * L * G
    ).clamp_min(0.0) * pairs

    Z3_sum = M3.triu(diagonal=1).sum((-2, -1))
    has_triples = (valid.sum(-1) >= 3) & (Z3_sum > tiny)
    P3 = torch.where(has_triples[:, None, None], M3 / Z3_sum.clamp_min(tiny)[:, None, None], P2)
    return (1.0 - order_mix) * P2 + order_mix * P3


class CMRPAttBlock(nn.Module):
    def __init__(self, size, dropout, strength=4.0, order_mix=0.5,
                 temp_scale=True, l2_norm=True, max_gamma=0.12):
        super().__init__()
        self.sampler = nn.Linear(size, size, bias=False)
        self.norm1 = nn.LayerNorm(size)
        self.norm2 = nn.LayerNorm(size)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(size, size * 4),
            nn.GELU(),
            nn.Linear(size * 4, size),
        )
        self.strength = float(strength)
        self.order_mix = float(order_mix)
        self.temp_scale = bool(temp_scale)
        self.l2_norm = bool(l2_norm)
        self.max_gamma = float(max_gamma)
        if self.max_gamma > 0.0:
            self.raw_gamma = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_parameter('raw_gamma', None)

    def reset_scalars(self):
        if self.raw_gamma is not None:
            nn.init.zeros_(self.raw_gamma)

    def dependency_weights(self, x, valid):
        prob = multi_order_dpp_probabilities(self.sampler(x), valid, self.order_mix)
        size = prob.shape[1]
        lengths = valid.sum(-1).to(prob.dtype)
        if self.temp_scale:
            pairs_n = (lengths * (lengths - 1.0) / 2.0).clamp_min(1.0)
            eff_lambda = self.strength * (pairs_n / 6.0).clamp_min(1.0).sqrt()
        else:
            eff_lambda = prob.new_full((prob.shape[0],), self.strength)

        exponent = -eff_lambda[:, None, None] * prob
        if self.raw_gamma is not None:
            idx = torch.arange(size, device=x.device)
            lag = (idx[:, None] - idx[None, :]).clamp_min(0).to(prob.dtype)[None, :, :]
            gamma = self.max_gamma * torch.sigmoid(self.raw_gamma)
            exponent = exponent - gamma * lag

        weights = torch.exp(exponent)
        eye = torch.eye(size, dtype=torch.bool, device=x.device)[None, :, :]
        weights = torch.where(eye, torch.ones_like(weights), weights)
        allowed = valid[:, :, None] & valid[:, None, :] & torch.ones(size, size, dtype=x.device is not None and torch.bool or torch.bool, device=x.device).tril()
        weights = weights * allowed

        if self.l2_norm:
            tiny = torch.finfo(x.dtype).tiny
            weights = weights / weights.square().sum(-1, keepdim=True).clamp_min(tiny).sqrt()
        return weights

    def forward(self, x, valid):
        weights = self.dependency_weights(x, valid)
        x = self.norm1(x + self.dropout(weights @ x))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x * valid.unsqueeze(-1)


class CMRPAtt(SequentialModel):
    reader, runner = 'SeqReader', 'BaseRunner'
    Dataset = FastSequentialDataset
    extra_log_args = [
        'emb_size', 'num_layers', 'patt_lambda', 'order_mix',
        'temp_scale', 'l2_norm', 'max_gamma', 'rev_pos', 'dual_pool', 'cl_weight',
    ]

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64)
        parser.add_argument('--num_layers', type=int, default=1)
        parser.add_argument('--patt_lambda', type=float, default=4.0)
        parser.add_argument('--order_mix', type=float, default=0.5)
        parser.add_argument('--temp_scale', type=int, choices=[0, 1], default=1)
        parser.add_argument('--l2_norm', type=int, choices=[0, 1], default=1)
        parser.add_argument('--max_gamma', type=float, default=0.12)
        parser.add_argument('--rev_pos', type=int, choices=[0, 1], default=1)
        parser.add_argument('--dual_pool', type=int, choices=[0, 1], default=1)
        parser.add_argument('--cl_weight', type=float, default=0.5)
        parser.add_argument('--cl_temp', type=float, default=1.0)
        return SequentialModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.rev_pos = bool(args.rev_pos)
        self.dual_pool = bool(args.dual_pool)
        self.cl_weight = float(args.cl_weight)
        self.cl_temp = float(args.cl_temp)

        # Strictly train-only item empirical log-prior and train_clicked_set mask
        counts = np.zeros(self.item_num, dtype=np.float64)
        for it in corpus.data_df['train']['item_id']:
            counts[int(it)] += 1.0
        counts[0] = 1.0
        probs = np.maximum(counts, 1.0) / max(counts[1:].sum(), 1.0)
        self.register_buffer('train_log_prob', torch.from_numpy(np.log(probs).astype(np.float32)), persistent=False)

        seen_mat = np.zeros((self.user_num, self.item_num), dtype=np.bool_)
        for u, items in corpus.train_clicked_set.items():
            uid = int(u)
            if 0 <= uid < self.user_num and len(items) > 0:
                arr = np.fromiter((int(x) for x in items if 0 <= int(x) < self.item_num), dtype=np.int64)
                seen_mat[uid, arr] = True
        self.register_buffer('train_seen', torch.from_numpy(seen_mat), persistent=False)

        self.i_embeddings = nn.Embedding(self.item_num, args.emb_size, padding_idx=0)
        self.p_embeddings = nn.Embedding(self.history_max + 1, args.emb_size, padding_idx=0)
        self.input_norm = nn.LayerNorm(args.emb_size)
        self.input_dropout = nn.Dropout(args.dropout)
        self.blocks = nn.ModuleList([
            CMRPAttBlock(
                args.emb_size, args.dropout,
                strength=args.patt_lambda, order_mix=args.order_mix,
                temp_scale=bool(args.temp_scale), l2_norm=bool(args.l2_norm),
                max_gamma=args.max_gamma,
            )
            for _ in range(args.num_layers)
        ])
        if self.dual_pool:
            self.raw_pool = nn.Parameter(torch.tensor(-1.5))
        else:
            self.register_parameter('raw_pool', None)

        self.apply(self.init_weights)
        for blk in self.blocks:
            blk.reset_scalars()
        if self.raw_pool is not None:
            nn.init.constant_(self.raw_pool, -1.5)

    def encode_sequence(self, history, lengths):
        batch_size, seq_len = history.shape
        valid = history > 0
        if self.rev_pos:
            rng = torch.arange(seq_len, device=history.device)[None, :]
            positions = ((lengths[:, None] - rng) * valid.long()).clamp_min(0)
        else:
            positions = torch.arange(1, seq_len + 1, device=history.device)[None, :] * valid.long()
        x = self.i_embeddings(history) + self.p_embeddings(positions)
        x = self.input_dropout(self.input_norm(x)) * valid.unsqueeze(-1)
        for block in self.blocks:
            x = block(x, valid)
        row = torch.arange(batch_size, device=history.device)
        last_vec = x[row, lengths - 1]
        if self.raw_pool is not None:
            mean_vec = x.sum(dim=1) / lengths[:, None].to(x.dtype).clamp_min(1.0)
            alpha = torch.sigmoid(self.raw_pool)
            return (1.0 - alpha) * last_vec + alpha * mean_vec
        return last_vec

    def forward(self, feed_dict):
        user = self.encode_sequence(feed_dict['history_items'], feed_dict['lengths'])
        scores = (user[:, None, :] * self.i_embeddings(feed_dict['item_id'])).sum(-1)
        out = {'prediction': scores}
        if feed_dict['phase'] == 'train' and self.cl_weight > 0.0 and 'target_id' in feed_dict:
            out['user_vec'] = user
            out['target_id'] = feed_dict['target_id']
            out['user_id'] = feed_dict['user_id']
        return out

    def loss(self, out_dict):
        bpr = super().loss(out_dict)
        if self.cl_weight <= 0.0 or 'target_id' not in out_dict:
            return bpr
        u = out_dict['user_vec']
        pos_ids = out_dict['target_id']
        u_ids = out_dict['user_id']
        batch_size = u.shape[0]
        pos_emb = self.i_embeddings(pos_ids)
        logits = (u @ pos_emb.transpose(0, 1)) / self.cl_temp - self.train_log_prob[pos_ids][None, :]
        eye = torch.eye(batch_size, dtype=torch.bool, device=u.device)
        seen_mask = self.train_seen[u_ids[:, None], pos_ids[None, :]]
        false_neg = (seen_mask | (pos_ids[:, None] == pos_ids[None, :])) & (~eye)
        logits = logits.masked_fill(false_neg, -1e9)
        cl = F.cross_entropy(logits, torch.arange(batch_size, device=u.device))
        return (1.0 - self.cl_weight) * bpr + self.cl_weight * cl
