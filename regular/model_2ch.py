import torch
import torch.nn as nn
import numpy as np
import random
import os
import pickle
import math
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.metrics import confusion_matrix
from collections import OrderedDict
import argparse
from data_generation import generate_three_class_light_curves


class ConvShapeletFilter(nn.Module):

    def __init__(self, shapelet_length, num_shapelets, eps=1e-6, k_top=5):
        super().__init__()
        self.shapelet_length = shapelet_length
        self.num_shapelets = num_shapelets
        self.eps = eps
        self.k_top = k_top

        kernel = torch.randn(num_shapelets, shapelet_length) * 0.1
        self.shapelets = nn.Parameter(kernel)

        self.num_output_features = 4
        self.last_topk_positions = None


    def forward(self, x):

        B, T = x.shape
        L = self.shapelet_length

        x_win = x.unfold(1, L, 1)
        N = x_win.size(1)


        mu_x = x_win.mean(dim=2, keepdim=True)
        x_norm = x_win - mu_x


        S = self.shapelets
        mu_s = S.mean(dim=1, keepdim=True)
        S_norm = S - mu_s


        corr = torch.einsum('bnl,kl->bnk', x_norm, S_norm)


        k_val = min(self.k_top, N)
        topk_vals, topk_idx = torch.topk(corr, k=k_val, dim=1)

        if not self.training:
             self.last_topk_positions = topk_idx

        p1 = topk_vals[:, 0, :]

        if k_val >= 2:
            p2 = topk_vals[:, 1, :]
        else:
            p2 = p1

        p_mean = topk_vals.mean(dim=1)

        dominance = torch.relu(p1 - p2)

        fused_features = torch.cat([p1, p_mean, p2, dominance], dim=1)

        return fused_features


class MultiScaleShapeletFilter(nn.Module):

    def __init__(self, groups, k_top=5):
        super().__init__()
        self.groups = nn.ModuleList([
            ConvShapeletFilter(length, num, k_top=k_top) for length, num in groups
        ])
        self.num_shapelets = sum(num for _, num in groups)
        self.shapelet_length = groups[-1][0]
        self.num_output_features = 4

    def forward(self, x):
        return torch.cat([g(x) for g in self.groups], dim=1)


class GenericTransformer(nn.Module):

    def __init__(self, input_channels, d_gen, kernel_size=8,
                 n_heads=4, num_layers=1, max_len=1024,
                 shapelet_feat_dim=120):
        super().__init__()

        self.conv1 = nn.Conv1d(input_channels, d_gen, kernel_size, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm1d(d_gen)
        self.conv2 = nn.Conv1d(d_gen, d_gen, kernel_size, padding=kernel_size//2)
        self.bn2 = nn.BatchNorm1d(d_gen)
        self.act = nn.GELU()

        self.d_gen = d_gen
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_gen))
        self.shapelet_proj = nn.Linear(shapelet_feat_dim, d_gen)
        self.pos_emb = nn.Embedding(max_len + 2, d_gen)

        encoder = nn.TransformerEncoderLayer(d_model=d_gen, nhead=n_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder, num_layers=num_layers)


    def forward(self, x_time, x_shapelet):


        out_time = self.act(self.bn1(self.conv1(x_time)))
        out_time = self.act(self.bn2(self.conv2(out_time)))
        out_time = out_time.transpose(1, 2)
        B, T, C = out_time.shape

        out_shape = self.shapelet_proj(x_shapelet)
        out_shape = out_shape.unsqueeze(1)

        cls_tokens = self.cls_token.expand(B, -1, -1)

        out = torch.cat((cls_tokens, out_shape, out_time), dim=1)

        total_len = T + 2
        pos = torch.arange(total_len, device=out.device).unsqueeze(0).expand(B, total_len)

        if total_len > self.pos_emb.num_embeddings:
            pos = pos[:, :self.pos_emb.num_embeddings]
            out = out[:, :self.pos_emb.num_embeddings, :]

        out = out + self.pos_emb(pos)

        enc = self.transformer(out)

        return enc[:, 0, :]


class ShapeFormerConv(nn.Module):

    def __init__(self, input_channels, num_shapelets, shapelet_length,
                 d_gen, num_classes, max_seq_len=1024, groups=None):
        super().__init__()
        if groups:
            self.shapelet_filter = MultiScaleShapeletFilter(groups, k_top=5)
            shapelet_output_dims = sum(num for _, num in groups) * 4
        else:
            self.shapelet_filter = ConvShapeletFilter(
                shapelet_length, num_shapelets, k_top=5
            )
            shapelet_output_dims = num_shapelets * 4
        self.generic = GenericTransformer(
            input_channels=input_channels,
            d_gen=d_gen,
            max_len=max_seq_len,
            shapelet_feat_dim=shapelet_output_dims
        )
        self.fc_class = nn.Linear(d_gen, num_classes)
        self.fc_peak = nn.Linear(d_gen, 1)

    def forward(self, x):
        x_flux_only = x[:, 0, :]
        shape_scores = self.shapelet_filter(x_flux_only)
        gen_feat = self.generic(x, shape_scores)
        out_class = self.fc_class(gen_feat)
        out_peak = torch.sigmoid(self.fc_peak(gen_feat)).squeeze(-1)
        return out_class, out_peak


def init_conv_shapelets(X_train_data, shapelet_length, num_shapelets, seed=0):
    if isinstance(X_train_data, torch.Tensor):
        X_train_data = X_train_data.cpu().numpy()


    if X_train_data.ndim == 3:

        X_time = X_train_data[:, 0, :]
    else:
        X_time = X_train_data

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
    return torch.tensor(np.stack(kernels, axis=0), dtype=torch.float32)


def init_multi_scale_shapelets(X_train_data, groups, seed=0):
    return {i: init_conv_shapelets(X_train_data, length, num, seed=seed)
            for i, (length, num) in enumerate(groups)}


def train_model(model, optimizer,
                criterion_class,
                criterion_reg,
                lambda_peak,
                X_train, y_train_class, y_train_peak,
                X_val, y_val_class, y_val_peak,
                epochs=50, batch_size=32, patience=5, min_delta=0.0,
                device=torch.device('cpu')):

    model.to(device)
    X_train = X_train.to(device)
    y_train_class = y_train_class.to(device)
    y_train_peak = y_train_peak.to(device)
    X_val = X_val.to(device)
    y_val_class = y_val_class.to(device)
    y_val_peak = y_val_peak.to(device)

    best_vl, no_imp, best_state = float('inf'), 0, None
    history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_peak_mae': []}

    for ep in range(1, epochs + 1):
        model.train()
        tl = 0.0
        perm = torch.randperm(len(X_train), device=device)

        for i in range(0, len(X_train), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb_class, yb_peak = X_train[idx], y_train_class[idx], y_train_peak[idx]

            optimizer.zero_grad()

            logits_class, logits_peak = model(xb)


            loss_C = criterion_class(logits_class, yb_class)


            loss_R_unmasked = criterion_reg(logits_peak, yb_peak)
            mask = (yb_class != 0).float()
            loss_R = (loss_R_unmasked * mask).sum() / mask.sum().clamp(min=1.0)


            loss = loss_C + lambda_peak * loss_R

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tl += loss.item() * xb.size(0)

        tr_loss = tl / len(X_train)


        model.eval()
        with torch.no_grad():
            vl = 0.0
            all_preds_val_class = []
            all_y_val_class = []
            total_peak_mae = 0.0
            num_flare_samples = 0

            for i in range(0, len(X_val), batch_size):
                xb_val, yb_val_class, yb_val_peak = X_val[i:i+batch_size], y_val_class[i:i+batch_size], y_val_peak[i:i+batch_size]

                logits_class_val, logits_peak_val = model(xb_val)

                v_loss_C = criterion_class(logits_class_val, yb_val_class)
                v_loss_R_unmasked = criterion_reg(logits_peak_val, yb_val_peak)
                v_mask = (yb_val_class != 0).float()
                v_loss_R = (v_loss_R_unmasked * v_mask).sum() / v_mask.sum().clamp(min=1.0)
                v_loss = v_loss_C + lambda_peak * v_loss_R

                vl += v_loss.item() * xb_val.size(0)

                all_preds_val_class.append(logits_class_val.argmax(dim=1))
                all_y_val_class.append(yb_val_class)

                peak_abs_error = torch.abs(logits_peak_val - yb_val_peak)
                total_peak_mae += (peak_abs_error * v_mask).sum().item()
                num_flare_samples += v_mask.sum().item()

            vl_loss = vl / len(X_val)

            preds_class_cat = torch.cat(all_preds_val_class)
            y_val_class_cat = torch.cat(all_y_val_class)

            correct = (preds_class_cat == y_val_class_cat).float().sum().item()
            val_acc = correct / len(y_val_class_cat)
            val_peak_mae = total_peak_mae / max(1, num_flare_samples)

        history['train_loss'].append(tr_loss)
        history['val_loss'].append(vl_loss)
        history['val_acc'].append(val_acc)
        history['val_peak_mae'].append(val_peak_mae)

        print(f"Epoch {ep}: Tr Loss {tr_loss:.4f}, Val Loss {vl_loss:.4f}, Val Acc {val_acc:.4f}, Val Peak MAE {val_peak_mae:.4f}")

        if vl_loss + min_delta < best_vl:
            best_vl, no_imp, best_state = vl_loss, 0, model.state_dict()
        else:
            no_imp += 1
            if no_imp >= patience:
                print(f"Early stop at epoch {ep}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def evaluate_model(model, X_test, y_test_class, y_test_peak, device=torch.device('cpu'), batch_size=64):
    model.to(device)
    model.eval()
    X_test = X_test.to(device)
    y_test_class = y_test_class.to(device)
    y_test_peak = y_test_peak.to(device)

    all_preds_class = []
    all_preds_peak = []

    with torch.no_grad():
        for i in range(0, len(X_test), batch_size):
            xb_test = X_test[i:i+batch_size]
            logits_class_test, logits_peak_test = model(xb_test)
            all_preds_class.append(logits_class_test.argmax(dim=1))
            all_preds_peak.append(logits_peak_test)

    preds_class = torch.cat(all_preds_class)
    preds_peak = torch.cat(all_preds_peak)


    acc = (preds_class == y_test_class).float().mean().item()


    mask = (y_test_class != 0).float()
    peak_abs_error = torch.abs(preds_peak - y_test_peak)
    peak_mae = (peak_abs_error * mask).sum().item() / mask.sum().clamp(min=1.0).item()

    return acc, peak_mae, preds_class, preds_peak


def plot_conv_shapelets(model, num=9, save_prefix=None, outdir=None):
    shp = model.shapelet_filter.shapelets.detach().cpu().numpy()
    k = min(num, shp.shape[0])
    cols = int(math.sqrt(k)) or 1
    rows = math.ceil(k / cols)
    plt.figure(figsize=(cols * 3, rows * 3))
    for i in range(k):
        plt.subplot(rows, cols, i + 1)
        plt.plot(shp[i])
        plt.title(f"shapelet {i}")
        plt.axis('off')
    plt.tight_layout()
    if outdir is not None: os.makedirs(outdir, exist_ok=True)
    if save_prefix is not None:
        fname = save_prefix if not outdir else os.path.join(outdir, save_prefix)
        plt.savefig(fname + '_shapelets.jpg', dpi=300, bbox_inches='tight')
    plt.show(); plt.close()


def plot_test_conv_matches(model, X_test,
                           y_test_class, y_test_peak,
                           preds_class, preds_peak,
                           T_total, T_cadence,
                           num=5, outdir=None, save_prefix=None):

    FONT_SIZE = 25

    mpl.rcParams.update({
        'font.size': FONT_SIZE,
        'axes.titlesize': FONT_SIZE + 2,
        'axes.labelsize': FONT_SIZE,
        'xtick.labelsize': FONT_SIZE,
        'ytick.labelsize': FONT_SIZE,
        'legend.fontsize': FONT_SIZE,
    })

    model.eval()


    if X_test.ndim == 3:
        X_test_time = X_test[:, 0, :]
    else:
        X_test_time = X_test


    def to_cpu_np(tensor):
        if torch.is_tensor(tensor):
            return tensor.cpu().numpy()
        return np.asarray(tensor)

    X_test_cpu = to_cpu_np(X_test_time)
    y_test_class_cpu = to_cpu_np(y_test_class)
    y_test_peak_cpu = to_cpu_np(y_test_peak)
    preds_class_cpu = to_cpu_np(preds_class)
    preds_peak_cpu = to_cpu_np(preds_peak)

    indices = []
    y_flat = y_test_class_cpu.flatten()

    for class_id in [0, 1, 2]:
        class_indices = np.where(y_flat == class_id)[0]

        if len(class_indices) >= 2:
            chosen = np.random.choice(class_indices, 2, replace=False)
            indices.extend(chosen)
        else:
            indices.extend(class_indices)

    half = model.shapelet_filter.shapelet_length // 2
    if outdir is not None: os.makedirs(outdir, exist_ok=True)

    x_axis_steps = X_test_cpu.shape[1]

    for idx in indices:


        x_torch_single = X_test[idx:idx + 1]

        device = next(model.parameters()).device
        x_dev = x_torch_single.to(device)

        with torch.no_grad():
            _ = model(x_dev)
            positions_data = model.shapelet_filter.last_topk_positions

            if positions_data is None:
                continue

            positions_all = positions_data[0].detach().cpu().numpy()
            positions_flat = positions_all.flatten()

        curve = X_test_cpu[idx]

        plt.figure(figsize=(10, 6))

        time_steps = np.arange(len(curve))
        plt.scatter(time_steps*10, curve, s=20, label='light curve', color='tab:blue', alpha=0.7)

        true_label = int(y_test_class_cpu[idx].item())
        pred_label = int(preds_class_cpu[idx].item())

        title = f"Sample {idx}: True {true_label}, Pred {pred_label}"

        if true_label != 0:
            true_peak_norm = y_test_peak_cpu[idx].item()
            pred_peak_norm = preds_peak_cpu[idx].item()

            true_peak_days = true_peak_norm * T_total
            pred_peak_days = pred_peak_norm * T_total

            true_peak_idx = true_peak_days / T_cadence
            pred_peak_idx = pred_peak_days / T_cadence

            plt.axvline(true_peak_idx*10, color='red', linestyle=':', linewidth=2.5, label=f'True Peak ({true_peak_days:.0f} d)')
            plt.axvline(pred_peak_idx*10, color='green', linestyle=':', linewidth=2.5, label=f'Pred Peak ({pred_peak_days:.0f} d)')

            title += f" | Peak MAE: {abs(true_peak_days - pred_peak_days):.1f} days"

        plt.title(title)
        plt.xlabel("Time (steps)")
        plt.ylabel("Normalized magnitude")

        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = OrderedDict(zip(labels, handles))
        plt.legend(by_label.values(), by_label.keys())

        plt.tight_layout()

        if save_prefix is not None:
            fname = f"{save_prefix}_match_{idx}.jpg" if outdir is None else os.path.join(outdir, f"{save_prefix}_match_{idx}.eps")
            plt.savefig(fname, dpi=300, bbox_inches='tight')
        plt.show(); plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names, save_prefix=None, outdir=None):
    if torch.is_tensor(y_true): yt = y_true.cpu().numpy()
    else: yt = np.array(y_true)
    if torch.is_tensor(y_pred): yp = y_pred.cpu().numpy()
    else: yp = np.array(y_pred)
    cm = confusion_matrix(yt, yp, labels=list(range(len(class_names))))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, where=row_sums != 0) * 100
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm_pct, interpolation='nearest', cmap='Blues', vmin=0, vmax=100)
    cbar = fig.colorbar(im, ax=ax); cbar.set_label("Percentage (%)")
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    thresh = cm_pct.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm_pct[i, j] if row_sums[i] != 0 else 0.0
            ax.text(j, i, f"{val:.1f}%", ha='center', va='center',
                    color='white' if val > thresh else 'black')
    plt.tight_layout()
    if outdir is not None: os.makedirs(outdir, exist_ok=True)
    if save_prefix is not None:
        fname = save_prefix if not outdir else os.path.join(outdir, save_prefix)
        plt.savefig(fname + '_confmat.jpg', dpi=300, bbox_inches='tight')
    plt.show(); plt.close()


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', required=True, help='regular 2-channel cache produced by build_cache_2ch.py')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--out', default='regular_model.pth')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    with open(args.cache, 'rb') as f:
        d = pickle.load(f)
    keys = ['Xtr', 'ytr_c', 'ytr_p', 'Xva', 'yva_c', 'yva_p', 'Xte', 'yte_c', 'yte_p']
    missing = [k for k in keys if k not in d]
    if missing:
        raise KeyError(f'cache missing keys: {missing}')

    Xtr = np.asarray(d['Xtr'], dtype=np.float32)
    Xva = np.asarray(d['Xva'], dtype=np.float32)
    Xte = np.asarray(d['Xte'], dtype=np.float32)
    if Xtr.ndim != 3 or Xtr.shape[1] != 2:
        raise ValueError(f'regular cache must have shape [N,2,T], got {Xtr.shape}')
    seq_len = int(d.get('seq_len', Xtr.shape[-1]))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', device, 'seq_len:', seq_len, 'channels:', Xtr.shape[1])

    groups = [(max(1, int(round(d / 10))), 20) for d in (20, 90, 267)]
    model = ShapeFormerConv(
        input_channels=2,
        num_shapelets=sum(n for _, n in groups),
        shapelet_length=groups[-1][0],
        d_gen=512,
        num_classes=3,
        max_seq_len=seq_len,
        groups=groups,
    )
    init_map = init_multi_scale_shapelets(Xtr, groups, seed=123)
    for i, g in enumerate(model.shapelet_filter.groups):
        g.shapelets.data.copy_(init_map[i])

    Xtr_t = torch.from_numpy(Xtr).float()
    ytr_c = torch.from_numpy(np.asarray(d['ytr_c'], dtype=np.int64)).long()
    ytr_p = torch.from_numpy(np.asarray(d['ytr_p'], dtype=np.float32)).float()
    Xva_t = torch.from_numpy(Xva).float()
    yva_c = torch.from_numpy(np.asarray(d['yva_c'], dtype=np.int64)).long()
    yva_p = torch.from_numpy(np.asarray(d['yva_p'], dtype=np.float32)).float()
    Xte_t = torch.from_numpy(Xte).float()
    yte_c = torch.from_numpy(np.asarray(d['yte_c'], dtype=np.int64)).long()
    yte_p = torch.from_numpy(np.asarray(d['yte_p'], dtype=np.float32)).float()

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    crit_cls = nn.CrossEntropyLoss()
    crit_reg = nn.MSELoss(reduction='none')
    model, history = train_model(
        model, opt, crit_cls, crit_reg, 5.0,
        Xtr_t, ytr_c, ytr_p,
        Xva_t, yva_c, yva_p,
        epochs=args.epochs, batch_size=args.batch_size, patience=8,
        device=device,
    )

    test_acc, test_peak_mae, _, _ = evaluate_model(
        model, Xte_t, yte_c, yte_p, device=device, batch_size=64
    )
    print(f'test accuracy: {test_acc * 100:.2f}%')
    print(f'peak MAE (normalized): {test_peak_mae:.4f}')

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print('saved', args.out)
