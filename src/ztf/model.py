import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvShapeletFilter(nn.Module):


    def __init__(self, shapelet_length, num_shapelets, k_top=5):
        super().__init__()
        self.shapelet_length = shapelet_length
        self.num_shapelets = num_shapelets
        self.k_top = k_top
        self.shapelets = nn.Parameter(torch.randn(num_shapelets, shapelet_length) * 0.1)
        self.num_output_features = 4
        self.last_topk_positions = None


    def forward(self, x, need_resp=False):

        B, T = x.shape
        L = self.shapelet_length
        x_win = x.unfold(1, L, 1)
        N = x_win.size(1)
        x_norm = x_win - x_win.mean(dim=2, keepdim=True)
        S = self.shapelets
        S_norm = S - S.mean(dim=1, keepdim=True)
        corr = torch.einsum("bnl,kl->bnk", x_norm, S_norm)
        k = min(self.k_top, N)
        topk_vals, topk_idx = torch.topk(corr, k=k, dim=1)
        if not self.training:
            self.last_topk_positions = topk_idx
        p1 = topk_vals[:, 0, :]
        p2 = topk_vals[:, 1, :] if k >= 2 else p1
        p_mean = topk_vals.mean(dim=1)
        dominance = torch.relu(p1 - p2)
        feat = torch.cat([p1, p_mean, p2, dominance], dim=1)
        if need_resp:

            resp = corr.max(dim=2).values
            return feat, resp
        return feat


class MultiScaleShapeletFilter(nn.Module):


    def __init__(self, groups, k_top=5):
        super().__init__()
        self.groups = nn.ModuleList([
            ConvShapeletFilter(length, num, k_top=k_top) for length, num in groups
        ])
        self.num_shapelets = sum(num for _, num in groups)
        self.shapelet_length = groups[-1][0]
        self.num_output_features = 4


    def forward(self, x, need_resp=False):
        outs = []
        resps = []
        for g in self.groups:
            if need_resp:
                o, r = g(x, need_resp=True)
                outs.append(o); resps.append(r)
            else:
                outs.append(g(x))
        feat = torch.cat(outs, dim=1)
        if need_resp:
            return feat, resps
        return feat


class PeakCountBranch(nn.Module):


    def __init__(self, n_groups=3, k_peaks=5, min_sep=10, emb_dim=64):
        super().__init__()
        self.k_peaks = k_peaks
        self.min_sep = int(min_sep)

        self.norms = nn.ModuleList([nn.InstanceNorm1d(1, affine=False) for _ in range(n_groups)])
        self.gamma = nn.Parameter(torch.ones(n_groups))
        self.beta = nn.Parameter(torch.zeros(n_groups))
        self.proj = nn.Linear(n_groups * (k_peaks + 1), emb_dim)


    def forward(self, resps):

        feats = []
        for g, r in enumerate(resps):
            r1 = r.unsqueeze(1)
            rn = self.norms[g](r1).squeeze(1) * self.gamma[g] + self.beta[g]

            d1 = rn[:, 1:] - rn[:, :-1]
            k = 2 * self.min_sep + 1
            pooled = F.max_pool1d(rn.unsqueeze(1), kernel_size=k, stride=1,
                                  padding=self.min_sep).squeeze(1)
            lm = (d1[:, :-1] >= 0) & (d1[:, 1:] <= 0)
            is_peak = lm & (rn[:, 1:-1] >= pooled[:, 1:-1]) & (rn[:, 1:-1] > 0)
            peak_vals = rn[:, 1:-1] * is_peak.float()
            topk, _ = torch.topk(peak_vals, k=min(self.k_peaks, peak_vals.size(1)), dim=1)
            if topk.size(1) < self.k_peaks:
                topk = F.pad(topk, (0, self.k_peaks - topk.size(1)))
            n_peak = (is_peak.sum(dim=1).float() / 30.0).clamp(max=1.0).unsqueeze(1)
            feats.append(torch.cat([topk, n_peak], dim=1))
        return self.proj(torch.cat(feats, dim=1))


class GenericTransformer(nn.Module):


    def __init__(self, input_channels, d_gen, kernel_size=8, n_heads=4,
                 num_layers=1, max_len=1024, shapelet_feat_dim=240, dropout=0.1,
                 film_dim=0):
        super().__init__()
        self.conv1 = nn.Conv1d(input_channels, d_gen, kernel_size, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm1d(d_gen)
        self.conv2 = nn.Conv1d(d_gen, d_gen, kernel_size, padding=kernel_size // 2)
        self.bn2 = nn.BatchNorm1d(d_gen)
        self.act = nn.GELU()
        self.d_gen = d_gen
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_gen))
        self.shapelet_proj = nn.Linear(shapelet_feat_dim, d_gen)
        self.pos_emb = nn.Embedding(max_len + 2, d_gen)

        self.film_dim = int(film_dim)
        if self.film_dim > 0:
            self.film = nn.Linear(self.film_dim, 2 * d_gen)
        enc = nn.TransformerEncoderLayer(d_model=d_gen, nhead=n_heads,
                                         batch_first=True, dropout=dropout)
        self.transformer = nn.TransformerEncoder(enc, num_layers=num_layers)


    def forward(self, x_time, x_shapelet, film=None):

        L = x_time.shape[-1]
        valid = x_time[:, 2, :] > 0.5

        x_in = x_time.clone()
        x_in[:, :2, :] = x_in[:, :2, :] * valid.unsqueeze(1).float()
        o = self.act(self.bn1(self.conv1(x_in)))
        o = self.act(self.bn2(self.conv2(o)))

        o = o[:, :, :L].transpose(1, 2)
        B, T, _ = o.shape
        shp = self.shapelet_proj(x_shapelet).unsqueeze(1)
        cls = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls, shp, o], dim=1)
        total = T + 2
        pos = torch.arange(total, device=seq.device).unsqueeze(0).expand(B, total)

        key_padding_mask = torch.cat([
            torch.zeros(B, 2, dtype=torch.bool, device=x_time.device),
            ~valid
        ], dim=1)
        seq = seq + self.pos_emb(pos)
        if film is not None:
            g, b = self.film(film).chunk(2, dim=1)
            seq = seq * g.unsqueeze(1) + b.unsqueeze(1)
        return self.transformer(seq, src_key_padding_mask=key_padding_mask)[:, 0, :]


class ShapeFormerConv(nn.Module):


    def __init__(self, input_channels, num_shapelets, shapelet_length,
                 d_gen, num_classes, n_heads=4, num_layers=1,
                 max_seq_len=1024, k_top=5, dropout=0.1, groups=None):
        super().__init__()
        if groups is not None:
            self.shapelet_filter = MultiScaleShapeletFilter(groups, k_top=k_top)
            shp_dim = sum(n for _, n in groups) * 4
        else:
            self.shapelet_filter = ConvShapeletFilter(shapelet_length, num_shapelets, k_top=k_top)
            shp_dim = num_shapelets * 4

        self.generic = GenericTransformer(
            input_channels=input_channels, d_gen=d_gen, n_heads=n_heads,
            num_layers=num_layers, max_len=max_seq_len,
            shapelet_feat_dim=shp_dim, dropout=dropout)
        self.fc_class = nn.Linear(d_gen, num_classes)
        self.fc_peak = nn.Linear(d_gen, 1)


    def forward(self, x):


        x_flux = x[:, 0, :] * (x[:, 2, :] > 0.5).float()
        shp = self.shapelet_filter(x_flux)
        feat = self.generic(x, shp)
        out_class = self.fc_class(feat)
        out_peak = torch.sigmoid(self.fc_peak(feat)).squeeze(-1)
        return out_class, out_peak


def init_conv_shapelets(X_train, shapelet_length, num_shapelets, seed=0):


    if isinstance(X_train, torch.Tensor):
        X_train = X_train.cpu().numpy()
    X_time = X_train[:, 0, :] if X_train.ndim == 3 else X_train
    N, seq_len = X_time.shape
    rng = np.random.RandomState(seed)
    kernels = []
    for _ in range(num_shapelets):
        seq = X_time[rng.randint(N)]
        pos = int(np.argmax(seq))
        start = max(0, pos - shapelet_length // 2)
        end = start + shapelet_length
        if end > seq_len:
            end = seq_len
            start = end - shapelet_length
        patch = seq[start:end].copy()
        if patch.shape[0] != shapelet_length:
            padded = np.zeros(shapelet_length, dtype=patch.dtype)
            padded[:patch.shape[0]] = patch
            patch = padded
        kernels.append(patch)
    return torch.tensor(np.stack(kernels), dtype=torch.float32)


def init_multi_scale_shapelets(X_train, groups, seed=0):

    return {i: init_conv_shapelets(X_train, length, num, seed=seed)
            for i, (length, num) in enumerate(groups)}


@torch.no_grad()

def mc_dropout_predict(model, X, n_samples=50, batch_size=256, device="cpu"):


    model.to(device)
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.eval()
    N = len(X)
    probs_accum = np.zeros((n_samples, N, model.fc_class.out_features), dtype=np.float32)
    for s in range(n_samples):
        outs = []
        for i in range(0, N, batch_size):
            xb = X[i:i + batch_size].to(device)
            logits, _ = model(xb)
            outs.append(torch.softmax(logits, dim=1).cpu().numpy())
        probs_accum[s] = np.concatenate(outs, axis=0)
    mean_probs = probs_accum.mean(axis=0)
    unc = probs_accum.std(axis=0).sum(axis=1)
    return mean_probs, unc
