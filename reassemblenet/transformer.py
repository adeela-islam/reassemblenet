import math
import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from .nn import timestep_embedding


def _contour_basis(poly):
    incoming = F.normalize(poly - poly.roll(1, 0), dim=1)
    outgoing = incoming.roll(-1, 0)
    tangent = incoming + outgoing
    beta = th.atan2(tangent[:, 1], tangent[:, 0])
    cross = outgoing[:, 0] * incoming[:, 1] - outgoing[:, 1] * incoming[:, 0]
    turn = th.atan2(cross, (incoming * outgoing).sum(1))
    return th.stack((
        th.ones_like(beta),
        beta.cos(), beta.sin(),
        (2.0 * beta).cos(), (2.0 * beta).sin(),
        (3.0 * beta).cos(), (3.0 * beta).sin(),
        (4.0 * beta).cos(), (4.0 * beta).sin(),
        turn, turn.abs(),
    ), dim=1)


def _inside_polygon(pts, poly):
    px, py = pts[..., 0:1], pts[..., 1:2]
    v1, v2 = poly, poly.roll(-1, 0)
    x1, y1, x2, y2 = v1[:, 0], v1[:, 1], v2[:, 0], v2[:, 1]
    cond = (y1 > py) != (y2 > py)
    x_int = x1 + (py - y1) * (x2 - x1) / (y2 - y1 + 1e-12)
    return ((cond & (px < x_int)).sum(dim=-1) % 2) == 1


def _filter_pose_hypotheses(rot, trans, scores, sub_pts, max_keep=32, dist_thr=0.017):
    ord_all = scores.argsort(descending=True)
    r_a, t_a, sc_a = rot[ord_all], trans[ord_all], scores[ord_all]
    ang_a = th.atan2(r_a[:, 0, 1], r_a[:, 0, 0])
    keys = (
        (th.round(ang_a / 0.08).long() + 500) * 100000000
        + (th.round(t_a[:, 0] / 0.015).long() + 5000) * 10000
        + (th.round(t_a[:, 1] / 0.015).long() + 5000)
    )
    sk, pm = th.sort(keys, stable=True)
    fst = th.ones_like(sk, dtype=th.bool)
    fst[1:] = sk[1:] != sk[:-1]
    u_i = pm[fst].sort().values[:600]
    r_s, t_s, sc_s = r_a[u_i], t_a[u_i], sc_a[u_i]
    wj_all = th.matmul(sub_pts[None].expand(len(sc_s), -1, -1), r_s) + t_s[:, None, :]
    close = ((wj_all[:, None] - wj_all[None, :]).norm(dim=-1).mean(-1) < dist_thr).cpu().numpy()
    kept = []
    alive = np.ones(len(sc_s), dtype=bool)
    for k in range(len(sc_s)):
        if not alive[k]:
            continue
        kept.append(k)
        if len(kept) >= max_keep:
            break
        alive[close[k]] = False
    kt = th.tensor(kept, device=rot.device, dtype=th.long)
    return r_s[kt], t_s[kt], sc_s[kt]

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = th.arange(max_len).unsqueeze(1)
        div_term = th.exp(th.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = th.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = th.sin(position * div_term)
        pe[0, :, 1::2] = th.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, embedding_dim]
        """
        x = x + self.pe[0:1, :x.size(1)]
        return self.dropout(x)

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout, activation):
        super().__init__() 
        # We set d_ff as a default to 2048
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model)
        self.activation = activation
    def forward(self, x):
        x = self.dropout(self.activation(self.linear_1(x)))
        x = self.linear_2(x)
        return x

def attention(q, k, v, d_k, mask=None, dropout=None, bias=None, return_probs=False):
    scores = th.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    if bias is not None:
        scores = scores + bias
    if mask is not None:
        mask = mask.unsqueeze(1)
        scores = scores.masked_fill(mask == 1, -1e9)
    probs = F.softmax(scores, dim=-1)
    if mask is not None:
        probs = probs.masked_fill((mask == 1).all(dim=-1, keepdim=True), 0)
    scores = dropout(probs) if dropout is not None else probs
    output = th.matmul(scores, v)
    if return_probs:
        return output, probs
    return output


class MultiHeadAttention(nn.Module):
    def __init__(self, heads, d_model, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_model // heads
        self.h = heads
        self.q_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, d_model)

    def project_qk(self, q, k):
        bs = q.size(0)
        q = self.q_linear(q).view(bs, -1, self.h, self.d_k).transpose(1, 2)
        k = self.k_linear(k).view(bs, -1, self.h, self.d_k).transpose(1, 2)
        return q, k

    def forward(self, q, k, v, mask=None, bias=None, return_probs=False):
        bs = q.size(0)
        q, k = self.project_qk(q, k)
        v = self.v_linear(v).view(bs, -1, self.h, self.d_k).transpose(1, 2)
        if return_probs:
            scores, probs = attention(q, k, v, self.d_k, mask, self.dropout, bias=bias, return_probs=True)
            concat = scores.transpose(1, 2).contiguous().view(bs, -1, self.d_model)
            return self.out(concat), probs
        scores = attention(q, k, v, self.d_k, mask, self.dropout, bias=bias)
        concat = scores.transpose(1, 2).contiguous().view(bs, -1, self.d_model)
        return self.out(concat)


def _intrinsic_contour_features(poly, local_tang, same_piece):
    local_norm = th.stack((-local_tang[..., 1], local_tang[..., 0]), dim=-1)
    diff = poly[:, None, :, :] - poly[:, :, None, :]
    d_par = (diff * local_tang[:, :, None, :]).sum(-1)
    d_perp = (diff * local_norm[:, :, None, :]).sum(-1)
    dist2 = d_par.square() + d_perp.square()
    eye = th.eye(poly.size(1), dtype=th.bool, device=poly.device)[None]
    valid_pair = same_piece & ~eye
    valid_f = valid_pair.float()
    shells = [poly.norm(dim=-1, keepdim=True) * 10.0]
    for sigma in (0.015, 0.035, 0.08, 0.18):
        w = th.exp(-dist2 / (2.0 * sigma * sigma)) * valid_f
        w_sum = w.sum(-1, keepdim=True)
        denom = w_sum.clamp_min(1e-6) * sigma
        shells.append((w * d_par).sum(-1, keepdim=True) / denom)
        shells.append((w * d_perp).sum(-1, keepdim=True) / denom)
        shells.append((w * d_par.abs()).sum(-1, keepdim=True) / denom)
        shells.append((w * d_perp.abs()).sum(-1, keepdim=True) / denom)
        shells.append(th.log1p(w_sum))
    return th.cat(shells, dim=-1)


def _center_and_normalize_texture(feats, valid_tok):
    mask_f = valid_tok.unsqueeze(-1).float()
    denom = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_f = (feats * mask_f).sum(dim=1, keepdim=True) / denom
    centered = F.normalize(feats - mean_f, dim=-1)
    raw_norm = F.normalize(feats, dim=-1)
    return 0.5 * centered + 0.5 * raw_norm


class EncoderLayer(nn.Module):
    def __init__(self, d_model, heads, dropout, activation):
        super().__init__()
        self.heads = heads
        self.norm_1 = nn.LayerNorm(d_model, elementwise_affine=True)
        self.norm_2 = nn.LayerNorm(d_model, elementwise_affine=True)
        self.self_attn = MultiHeadAttention(heads, d_model, dropout=dropout)
        self.gen_attn = MultiHeadAttention(heads, d_model, dropout=dropout)
        self.ff = FeedForward(d_model, d_model * 2, dropout, activation)
        self.dropout = nn.Dropout(dropout)
        self.dist_weight = nn.Parameter(th.full((heads,), 1.5))
        self.tang_weight = nn.Parameter(th.full((heads,), 0.5))
        self.time_to_geo = nn.Linear(d_model, heads)
        self.pose_gate = nn.Linear(d_model, heads)
        nn.init.constant_(self.pose_gate.bias, -1.5)
        self.geo_proj = nn.Linear(heads * 2, d_model)

    def forward(self, x, self_mask, gen_mask, inter_mask=None, frame_pose=None, pred_pose=None,
                poly=None, local_tang=None, same_piece_w=None, is_anchor0=None, time_emb=None):
        x2 = self.norm_1(x)
        if frame_pose is None:
            x = x + self.dropout(self.self_attn(x2, x2, x2, self_mask)) \
                    + self.dropout(self.gen_attn(x2, x2, x2, gen_mask))
            x2 = self.norm_2(x)
            return x + self.dropout(self.ff(x2))

        fm = th.matmul(same_piece_w, frame_pose)
        s_est = fm[..., :2].clamp(-0.75, 0.75)
        r_unit = F.normalize(fm[..., 2:], dim=-1, eps=1e-4)
        if is_anchor0 is not None:
            anchor_rot = r_unit.new_tensor([1.0, 0.0]).view(1, 1, 2)
            r_unit = th.where(is_anchor0, anchor_rot, r_unit)

        c_u, d_u = r_unit[..., 0:1], r_unit[..., 1:2]
        w_pos = th.cat((poly[..., 0:1] * c_u - poly[..., 1:2] * d_u,
                        poly[..., 0:1] * d_u + poly[..., 1:2] * c_u), dim=-1) + s_est
        w_tang = th.cat((local_tang[..., 0:1] * c_u - local_tang[..., 1:2] * d_u,
                         local_tang[..., 0:1] * d_u + local_tang[..., 1:2] * c_u), dim=-1)

        w_dist = th.cdist(w_pos, w_pos)
        tang_dot = th.matmul(w_tang, w_tang.transpose(-2, -1))
        geo_gate = th.sigmoid(self.time_to_geo(time_emb.squeeze(1)))[:, :, None, None]
        bias = geo_gate * (
            -F.softplus(self.dist_weight).view(1, -1, 1, 1) * w_dist.unsqueeze(1)
            - F.softplus(self.tang_weight).view(1, -1, 1, 1) * tang_dot.unsqueeze(1)
        )

        self_out = self.self_attn(x2, x2, x2, self_mask)
        inter_out, probs = self.gen_attn(x2, x2, x2, inter_mask, bias=bias, return_probs=True)

        w_bar = th.matmul(probs, w_pos.unsqueeze(1))
        v_bar = -th.matmul(probs, w_tang.unsqueeze(1))
        strength = v_bar.norm(dim=-1, keepdim=True)
        v_hat = v_bar / strength.clamp_min(1e-4)
        u_exp = local_tang.unsqueeze(1)
        p_exp = poly.unsqueeze(1)
        c_hat = u_exp[..., 0:1] * v_hat[..., 0:1] + u_exp[..., 1:2] * v_hat[..., 1:2]
        d_hat = u_exp[..., 0:1] * v_hat[..., 1:2] - u_exp[..., 1:2] * v_hat[..., 0:1]
        rot_p = th.cat((p_exp[..., 0:1] * c_hat - p_exp[..., 1:2] * d_hat,
                        p_exp[..., 0:1] * d_hat + p_exp[..., 1:2] * c_hat), dim=-1)
        s_hat = w_bar - rot_p
        pose_prop = th.cat((s_hat, c_hat, d_hat), dim=-1)

        pm = th.matmul(same_piece_w, pred_pose)
        h_gate = th.sigmoid(self.pose_gate(x2)).transpose(1, 2).unsqueeze(-1) * strength.clamp(max=1.0)
        pose_step = (h_gate * (pose_prop - pm.unsqueeze(1))).mean(dim=1)
        pred_pose = pm + th.matmul(same_piece_w, pose_step)
        frame_pose = 0.4 * fm + 0.6 * pred_pose

        pair_gap = (w_bar - w_pos.unsqueeze(1)).norm(dim=-1, keepdim=True)
        pair_stats = th.cat((strength, th.exp(-pair_gap * 20.0) * strength), dim=-1)
        pair_stats = pair_stats.permute(0, 2, 1, 3).reshape(x.size(0), x.size(1), self.heads * 2)

        x = x + self.dropout(self_out) + self.dropout(inter_out) + self.dropout(self.geo_proj(pair_stats))
        x2 = self.norm_2(x)
        x = x + self.dropout(self.ff(x2))
        return x, frame_pose, pred_pose


class TransformerModel(nn.Module):
    """
    The full Transformer model with timestep embedding.
    """

    def __init__(
        self,
        in_channels,
        condition_channels,
        model_channels,
        out_channels,
        use_checkpoint,
        rotation,
        use_image_features,
        use_geometry_only,
        use_global_texture_only,
        use_local_texture_only,
        use_geometry_and_global_texture,
        use_geometry_and_local_texture,
        use_local_and_global_texture,
        use_geometry_global_local_texture,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.condition_channels = 290 if condition_channels == 258 else condition_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.time_channels = model_channels
        self.use_checkpoint = use_checkpoint
        self.num_layers = 6
        self.rotation = rotation
        self.use_image_features = use_image_features
        self.use_geometry_only = use_geometry_only
        self.use_global_texture_only = use_global_texture_only
        self.use_local_texture_only = use_local_texture_only
        self.use_geometry_and_global_texture = use_geometry_and_global_texture
        self.use_geometry_and_local_texture = use_geometry_and_local_texture
        self.use_local_and_global_texture = use_local_and_global_texture
        self.use_geometry_global_local_texture = use_geometry_global_local_texture

        self.has_geometry = (
            self.use_geometry_only
            or self.use_geometry_and_global_texture
            or self.use_geometry_and_local_texture
            or self.use_geometry_global_local_texture
        )
        self.has_global_texture = (
            self.use_global_texture_only
            or self.use_geometry_and_global_texture
            or self.use_local_and_global_texture
            or self.use_geometry_global_local_texture
        )
        self.has_local_texture = (
            self.use_local_texture_only
            or self.use_geometry_and_local_texture
            or self.use_local_and_global_texture
            or self.use_geometry_global_local_texture
        )
        self.activation = nn.SiLU()

        self.time_embed = nn.Sequential(
            nn.Linear(self.model_channels, self.model_channels),
            nn.SiLU(),
            nn.Linear(self.model_channels, self.time_channels),
        )
        self.time_norm = nn.LayerNorm(self.model_channels)
        self.input_emb = nn.Sequential(
            nn.Linear(self.in_channels, self.model_channels),
            nn.LayerNorm(self.model_channels),
        )
        self.condition_emb = nn.Linear(self.condition_channels, self.model_channels)
        self.cond_norm = nn.LayerNorm(self.model_channels)
        self.intrinsic_emb = nn.Sequential(
            nn.Linear(21, self.model_channels),
            nn.SiLU(),
            nn.Linear(self.model_channels, self.model_channels),
            nn.LayerNorm(self.model_channels),
        )
        if self.use_image_features:
            self.image_emb = nn.Sequential(
                nn.Linear(128, self.model_channels),
                nn.LayerNorm(self.model_channels),
            )
        if self.has_geometry:
            self.geometry_emb = nn.Sequential(
                nn.Linear(3, self.model_channels),
                nn.LayerNorm(self.model_channels),
            )
        if self.has_global_texture:
            self.global_texture_emb = nn.Sequential(
                nn.Dropout(0.15),
                nn.Linear(512, self.model_channels),
                nn.LayerNorm(self.model_channels),
            )
        if self.has_local_texture:
            self.local_texture_emb = nn.Sequential(
                nn.Dropout(0.15),
                nn.Linear(512, self.model_channels),
                nn.LayerNorm(self.model_channels),
            )

        self.init_pose = nn.Sequential(
            nn.Linear(self.model_channels, self.model_channels // 2),
            nn.SiLU(),
            nn.Linear(self.model_channels // 2, self.out_channels),
        )
        nn.init.zeros_(self.init_pose[-1].weight)
        nn.init.zeros_(self.init_pose[-1].bias)

        self.transformer_layers = nn.ModuleList(
            [EncoderLayer(self.model_channels, 4, 0.1, self.activation) for _ in range(self.num_layers)]
        )
        self.final_norm = nn.LayerNorm(self.model_channels)
        self.output_linear1 = nn.Linear(self.model_channels, self.model_channels)
        self.output_linear2 = nn.Linear(self.model_channels, self.model_channels // 2)
        self.output_linear3 = nn.Linear(self.model_channels // 2, self.out_channels)
        match_dim = max(16, self.model_channels // 2)
        self.match_q = nn.Linear(self.model_channels, match_dim)
        self.match_k = nn.Linear(self.model_channels, match_dim)

        self.register_buffer("geom_basis_proj", th.zeros(11, 512))
        self.register_buffer("local_feat_proj", th.zeros(512, 64))
        self.register_buffer("global_feat_proj", th.zeros(512, 32))
        self.register_buffer("pair_feat_mean", th.zeros(1, 29))
        self.register_buffer("pair_feat_std", th.ones(1, 29))
        self.register_buffer("has_pair_head", th.tensor(False))
        self.local_texture_mlp = nn.Sequential(
            nn.Dropout(0.35), nn.Linear(1035, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Dropout(0.25), nn.Linear(128, 64),
        )
        self.pair_mlp_1 = nn.Sequential(
            nn.Linear(24, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(64, 1),
        )
        self.pair_mlp_2 = nn.Sequential(
            nn.Linear(29, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.30),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

    def forward(self, x, timesteps, **kwargs):
        x_in = x.permute(0, 2, 1).float()
        self_mask = kwargs["self_mask"]
        gen_mask = kwargs["gen_mask"]
        same_piece = self_mask == 0
        valid_tok = same_piece.any(dim=-1)
        same_f = same_piece.float()
        same_piece_w = same_f / same_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        inter_mask = (gen_mask != 0) | same_piece

        time_raw = self.time_embed(timestep_embedding(timesteps, self.model_channels)).unsqueeze(1)
        time_emb = self.time_norm(time_raw)
        input_emb = self.input_emb(x_in)

        poly = kwargs["poly"].float()
        if "geom_feats" in kwargs:
            ang = kwargs["geom_feats"][..., 0].float() * math.pi
            local_tang = th.stack((ang.cos(), ang.sin()), dim=-1)
            curv = (kwargs["geom_feats"][..., 1].float() / math.pi).clamp(-1.0, 1.0).unsqueeze(-1)
        else:
            radial = F.normalize(poly, dim=-1)
            local_tang = th.stack((-radial[..., 1], radial[..., 0]), dim=-1)
            curv = th.zeros_like(poly[..., :1])

        if self.condition_channels > 0:
            cond = th.cat((poly * 8.0, kwargs["corner_indices"].float(), kwargs["room_indices"].float()), dim=2)
            if "selector_feats" in kwargs:
                cond = th.cat((cond, kwargs["selector_feats"].float()), dim=2)
            elif cond.size(2) < self.condition_channels:
                pad_sf = th.zeros(cond.size(0), cond.size(1), self.condition_channels - cond.size(2), device=cond.device)
                cond = th.cat((cond, pad_sf), dim=2)
            cond_emb = self.cond_norm(self.condition_emb(cond))
        else:
            cond_emb = 0

        intrinsic_emb = self.intrinsic_emb(_intrinsic_contour_features(poly, local_tang, same_piece))
        image_embedding = self.image_emb(kwargs["image_features"].float()) if self.use_image_features else 0
        geometric_embedding = self.geometry_emb(th.cat((local_tang, curv), dim=-1)) if self.has_geometry else 0
        global_texture_embedding = (
            self.global_texture_emb(_center_and_normalize_texture(kwargs["global_texture_feats"].float(), valid_tok))
            if self.has_global_texture else 0
        )
        local_texture_embedding = (
            self.local_texture_emb(_center_and_normalize_texture(kwargs["local_texture_feats"].float(), valid_tok))
            if self.has_local_texture else 0
        )

        has_other = (~inter_mask).any(dim=-1, keepdim=True)
        is_anchor0 = (kwargs["room_indices"][..., 1:2] > 0.5) & has_other if "room_indices" in kwargs else None

        out = (
            input_emb
            + cond_emb
            + intrinsic_emb
            + image_embedding
            + geometric_embedding
            + global_texture_embedding
            + local_texture_embedding
            + time_emb
        )
        frame_pose = th.matmul(same_piece_w, x_in)
        pred_pose = self.init_pose(th.matmul(same_piece_w, out))
        for layer in self.transformer_layers:
            out, frame_pose, pred_pose = layer(
                out, self_mask, gen_mask, inter_mask=inter_mask,
                frame_pose=frame_pose, pred_pose=pred_pose,
                poly=poly, local_tang=local_tang, same_piece_w=same_piece_w,
                is_anchor0=is_anchor0, time_emb=time_raw,
            )

        out_norm = self.final_norm(out)
        piece_feat = th.matmul(same_piece_w, out_norm)
        pooled = 0.85 * piece_feat + 0.15 * out_norm
        delta = self.output_linear3(self.output_linear2(self.activation(self.output_linear1(pooled))))
        pred = th.matmul(same_piece_w, pred_pose) + delta
        if is_anchor0 is not None:
            anchor_rot = pred.new_tensor([1.0, 0.0]).view(1, 1, 2)
            pred = th.cat((pred[..., :2], th.where(is_anchor0, anchor_rot, pred[..., 2:])), dim=-1)
        return pred.permute(0, 2, 1), None

    def _encode_local_texture(self, pieces_list, device):
        cleaned, bases = [], []
        for view in pieces_list:
            poly = view["poly"].float().to(device)
            basis = _contour_basis(poly)
            loc = (
                view["local_texture_feats"].float().to(device) - basis @ self.geom_basis_proj
                if "local_texture_feats" in view else th.zeros(len(poly), 512, device=device)
            )
            cleaned.append(loc)
            bases.append(basis)
        all_loc = th.cat(cleaned, 0)
        mu = all_loc.mean(0, keepdim=True)
        sd = all_loc.std(0, keepdim=True).clamp_min(1e-4)
        lengths = [len(c) for c in cleaned]
        lz_all = F.normalize((all_loc - mu) / sd, dim=-1)
        x_cat = th.cat((lz_all, F.normalize(all_loc - mu, dim=-1), th.cat(bases, 0)), dim=1)
        return F.normalize(self.local_texture_mlp(x_cat), dim=-1), lz_all, lengths

    @th.no_grad()
    def _prepare_pieces(self, pieces, device):
        perims = [float((p["poly"].roll(-1, 0) - p["poly"]).norm(dim=1).sum().item()) for p in pieces]
        step = float(np.clip(np.median(perims) / 165.0, 0.0015, 0.0035))
        lt_cat, lz_cat, lengths = self._encode_local_texture(pieces, device)
        lp_cat = F.normalize(lz_cat @ self.local_feat_proj, dim=-1)
        lt_all, lp_all, lz_all = lt_cat.split(lengths), lp_cat.split(lengths), lz_cat.split(lengths)

        has_glob = all("global_texture_feats" in p for p in pieces)
        if has_glob:
            g_all = th.cat([p["global_texture_feats"].float() for p in pieces], 0).to(device)
            g_mean = g_all.mean(0, keepdim=True)
            gp_all = F.normalize(F.normalize(g_all, dim=-1) @ self.global_feat_proj, dim=-1)
        else:
            g_mean, gp_all = None, None

        out = []
        for idx, (piece, perim, lt, lp, lz) in enumerate(zip(pieces, perims, lt_all, lp_all, lz_all)):
            poly = piece["poly"].float().to(device)
            if has_glob:
                glob_raw = piece["global_texture_feats"].float().to(device).squeeze(0)
                glob_c = F.normalize(glob_raw - g_mean.squeeze(0), dim=-1)
                glob_n = F.normalize(glob_raw, dim=-1)
                glob_p = gp_all[idx]
            else:
                glob_c = glob_n = glob_p = th.zeros(16, device=device)

            nxt = poly.roll(-1, 0)
            seg = nxt - poly
            seg_l = seg.norm(dim=1)
            raw_num = int(round(perim / step))
            num = max(44, min(280, raw_num) if len(pieces) > 25 else raw_num)
            cum = th.cat([th.zeros(1, device=device), seg_l.cumsum(0)])
            targets = th.linspace(0, perim, num + 1, device=device)[:-1]
            sidx = th.searchsorted(cum[1:], targets).clamp(max=len(poly) - 1)
            alpha = ((targets - cum[sidx]) / seg_l[sidx].clamp_min(1e-8)).unsqueeze(1)
            pts = poly[sidx] + alpha * seg[sidx]
            nidx = (sidx + 1) % len(poly)
            lt_s = F.normalize((1.0 - alpha) * lt[sidx] + alpha * lt[nidx], dim=-1)
            lp_s = F.normalize((1.0 - alpha) * lp[sidx] + alpha * lp[nidx], dim=-1)
            lz_s = F.normalize((1.0 - alpha) * lz[sidx] + alpha * lz[nidx], dim=-1)
            tang = F.normalize(pts.roll(-1, 0) - pts.roll(1, 0), dim=1)
            t_m2, t_p2 = tang.roll(2, 0), tang.roll(-2, 0)
            curv2 = t_p2[:, 0] * t_m2[:, 1] - t_p2[:, 1] * t_m2[:, 0]
            t_m5, t_p5 = tang.roll(5, 0), tang.roll(-5, 0)
            curv5 = t_p5[:, 0] * t_m5[:, 1] - t_p5[:, 1] * t_m5[:, 0]
            area = 0.5 * float((poly[:, 0] * nxt[:, 1] - poly[:, 1] * nxt[:, 0]).sum().abs().item())

            lo, hi = poly.amin(0), poly.amax(0)
            gx, gy = th.meshgrid(th.linspace(lo[0], hi[0], 18, device=device),
                                 th.linspace(lo[1], hi[1], 18, device=device), indexing="xy")
            grid = th.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
            inside = _inside_polygon(grid, poly)
            bdist = th.cdist(grid, pts).min(dim=-1).values
            strict_in = inside & (bdist > 2.2 * step)
            int_pts = grid[strict_in] if strict_in.sum() >= 3 else (grid[inside] if inside.any() else poly.mean(0, keepdim=True))
            sub_pts = pts[::max(1, len(pts) // 16)]

            out.append(dict(
                poly=poly, pts=pts, sub_pts=sub_pts, tang=tang, curv2=curv2, curv5=curv5,
                lt=lt_s, lp=lp_s, lz=lz_s, glob_c=glob_c, glob_n=glob_n, glob_p=glob_p,
                perim=perim, area=area, int_pts=int_pts, step=step,
            ))
        return out

    @th.no_grad()
    def _score_piece_pair(self, pi, pj, device, max_cands=0):
        step = pi["step"]
        pts_i, tang_i = pi["pts"], pi["tang"]
        pts_j, tang_j = pj["pts"], pj["tang"]
        len_i, len_j = len(pts_i), len(pts_j)
        pts_jr, tang_jr = pts_j.flip(0), -tang_j.flip(0)
        zi = th.complex(tang_i[:, 0], tang_i[:, 1])
        zjr = th.complex(tang_jr[:, 0], tang_jr[:, 1])

        cand_phis, cand_ts, cand_pri = [], [], []
        for win, rms_mul, stride in ((7, 2.2, 2), (14, 2.6, 2), (28, 3.0, 2), (50, 3.4, 3), (76, 3.8, 3)):
            if min(len_i, len_j) < win + 2:
                continue
            rms_lim = rms_mul * step
            si = th.arange(0, len_i, stride, device=device)
            sj = th.arange(0, len_j, stride, device=device)
            wi = zi[(si[:, None] + th.arange(win, device=device)[None, :]) % len_i]
            wj = zjr[(sj[:, None] + th.arange(win, device=device)[None, :]) % len_j]
            corr = th.matmul(wi, wj.conj().T) / win
            mag = corr.abs()
            pooled = F.max_pool2d(mag[None, None], kernel_size=3, stride=1, padding=1)[0, 0]
            is_peak = (mag >= pooled - 1e-5) & (mag > 0.72)
            grid_mask = th.zeros_like(is_peak)
            grid_mask[::3, ::3] = mag[::3, ::3] > 0.92
            rc = (is_peak | grid_mask).nonzero()
            if len(rc) == 0:
                continue
            r_idx, c_idx = si[rc[:, 0]], sj[rc[:, 1]]
            phases = th.angle(corr[rc[:, 0], rc[:, 1]])
            seg_i = pts_i[(r_idx[:, None] + th.arange(win, device=device)[None, :]) % len_i]
            seg_j = pts_jr[(c_idx[:, None] + th.arange(win, device=device)[None, :]) % len_j]
            co, sn = phases.cos()[:, None], phases.sin()[:, None]
            rot_j = th.stack((seg_j[..., 0] * co - seg_j[..., 1] * sn, seg_j[..., 0] * sn + seg_j[..., 1] * co), dim=-1)
            t_ij = (seg_i - rot_j).mean(dim=1)
            rms = (rot_j + t_ij[:, None, :] - seg_i).norm(dim=-1).mean(dim=1)
            keep = (rms < rms_lim).nonzero().squeeze(-1)
            if keep.numel() > 0:
                cand_phis.append(phases[keep]); cand_ts.append(t_ij[keep]); cand_pri.append(rms[keep])

        if not cand_phis:
            return None
        phis = th.cat(cand_phis, 0); ts = th.cat(cand_ts, 0); rmss = th.cat(cand_pri, 0)
        order = rmss.argsort()
        phis, ts = phis[order], ts[order]
        qp = th.round(phis / 0.065).long() + 500
        qx = th.round(ts[:, 0] / (3.4 * step)).long() + 5000
        qy = th.round(ts[:, 1] / (3.4 * step)).long() + 5000
        keys = qp * 100000000 + qx * 10000 + qy
        s_keys, perm = th.sort(keys, stable=True)
        first = th.ones_like(s_keys, dtype=th.bool)
        first[1:] = s_keys[1:] != s_keys[:-1]
        u_ord = perm[first].sort().values
        phis, ts = phis[u_ord], ts[u_ord]
        if max_cands > 0:
            phis, ts = phis[:max_cands], ts[:max_cands]

        bg_lt = float((pi["lt"].mean(0) * pj["lt"].mean(0)).sum().item())
        bg_lp = float((pi["lp"].mean(0) * pj["lp"].mean(0)).sum().item())
        bg_lz = float((pi["lz"].mean(0) * pj["lz"].mean(0)).sum().item())
        glob_c_sim = float((pi["glob_c"] * pj["glob_c"]).sum().item())
        glob_n_sim = float((pi["glob_n"] * pj["glob_n"]).sum().item())
        glob_p_sim = float((pi["glob_p"] * pj["glob_p"]).sum().item())
        nrm_i = th.stack((-tang_i[:, 1], tang_i[:, 0]), dim=-1)
        idx_li = th.arange(len_i, device=device)

        all_r, all_t, all_f1, all_f2 = [], [], [], []
        for st in range(0, len(phis), 512):
            p_c, t_c = phis[st:st + 512], ts[st:st + 512]
            kc = len(p_c)
            co, sn = p_c.cos(), p_c.sin()
            rot = th.stack((th.stack((co, sn), -1), th.stack((-sn, co), -1)), dim=-2)
            int_j_w = th.matmul(pj["int_pts"][None].expand(kc, -1, -1), rot) + t_c[:, None, :]
            ov_ji = _inside_polygon(int_j_w, pi["poly"]).float().mean(dim=1)
            int_i_loc = th.matmul(pi["int_pts"][None] - t_c[:, None, :], rot.transpose(1, 2))
            ov_ij = _inside_polygon(int_i_loc, pj["poly"]).float().mean(dim=1)
            poly_j_w = th.matmul(pj["poly"][None].expand(kc, -1, -1), rot) + t_c[:, None, :]
            diag = (th.maximum(pi["poly"].amax(0)[None], poly_j_w.amax(1)) - th.minimum(pi["poly"].amin(0)[None], poly_j_w.amin(1))).norm(dim=-1)
            ok = (th.maximum(ov_ji, ov_ij) < 0.065) & (diag < 1.43)
            if not ok.any():
                continue
            rc, tc = rot[ok], t_c[ok]
            km = len(rc)

            for d_mul, a_min in ((2.9, 0.58), (1.9, 0.68)):
                wj = th.matmul(pts_j[None].expand(km, -1, -1), rc) + tc[:, None, :]
                tj = th.matmul(tang_j[None].expand(km, -1, -1), rc)
                dmat = th.cdist(pts_i[None].expand(km, -1, -1), wj)
                md_i, nn_j = dmat.min(dim=-1)
                _, nn_i = dmat.min(dim=1)
                back_i = nn_i.gather(1, nn_j)
                is_mutual = ((back_i - idx_li[None]).abs() <= 1) | ((back_i - idx_li[None]).abs() >= len_i - 1)
                anti = -(tang_i[None] * tj.gather(1, nn_j.unsqueeze(-1).expand(-1, -1, 2))).sum(-1)
                w_mut = (is_mutual & (md_i < d_mul * step) & (anti > a_min)).float()
                ws_m = w_mut.sum(1, keepdim=True)
                vk = ws_m.squeeze(-1) >= 5
                if vk.any():
                    ww = w_mut / ws_m.clamp_min(1.0)
                    src = pts_j[None].expand(km, -1, -1).gather(1, nn_j.unsqueeze(-1).expand(-1, -1, 2))
                    dst = pts_i[None].expand(km, -1, -1)
                    ms = (ww.unsqueeze(-1) * src).sum(1, keepdim=True)
                    md = (ww.unsqueeze(-1) * dst).sum(1, keepdim=True)
                    cov = th.matmul((src - ms).transpose(1, 2), ww.unsqueeze(-1) * (dst - md))
                    u_mat, _, vh_mat = th.linalg.svd(cov)
                    rn = th.matmul(u_mat, vh_mat)
                    det = th.linalg.det(rn)
                    u_fix = u_mat.clone()
                    u_fix[:, :, 1] *= th.where(det < 0, -1.0, 1.0).unsqueeze(1)
                    rn = th.matmul(u_fix, vh_mat)
                    tn = (md - th.matmul(ms, rn)).squeeze(1)
                    rc = th.where(vk[:, None, None], rn, rc)
                    tc = th.where(vk[:, None], tn, tc)

            int_j_w = th.matmul(pj["int_pts"][None].expand(km, -1, -1), rc) + tc[:, None, :]
            ov_ji = _inside_polygon(int_j_w, pi["poly"]).float().mean(dim=1)
            int_i_loc = th.matmul(pi["int_pts"][None] - tc[:, None, :], rc.transpose(1, 2))
            ov_ij = _inside_polygon(int_i_loc, pj["poly"]).float().mean(dim=1)
            ov_c = th.maximum(ov_ji, ov_ij)

            poly_j_w = th.matmul(pj["poly"][None].expand(km, -1, -1), rc) + tc[:, None, :]
            mn_xy = th.minimum(pi["poly"].amin(0)[None], poly_j_w.amin(1))
            mx_xy = th.maximum(pi["poly"].amax(0)[None], poly_j_w.amax(1))
            sp_c = (mx_xy - mn_xy).amax(dim=-1)
            diag_c = (mx_xy - mn_xy).norm(dim=-1)

            wj = th.matmul(pts_j[None].expand(km, -1, -1), rc) + tc[:, None, :]
            tj = th.matmul(tang_j[None].expand(km, -1, -1), rc)
            dmat = th.cdist(pts_i[None].expand(km, -1, -1), wj)
            md_i, nn_j = dmat.min(dim=-1)
            md_j, nn_i = dmat.min(dim=1)
            anti = -(tang_i[None] * tj.gather(1, nn_j.unsqueeze(-1).expand(-1, -1, 2))).sum(-1)
            c_med = (md_i < 3.4 * step) & (anti > 0.50)
            ok_f = (ov_c < 0.05) & (diag_c < 1.42) & (c_med.sum(1) >= 5)
            if not ok_f.any():
                continue
            rc, tc, ov_c, sp_c = rc[ok_f], tc[ok_f], ov_c[ok_f], sp_c[ok_f]
            md_i, nn_j, md_j, nn_i, anti, c_med, tj = md_i[ok_f], nn_j[ok_f], md_j[ok_f], nn_i[ok_f], anti[ok_f], c_med[ok_f], tj[ok_f]
            km = len(rc)

            c_sub = (md_i < 0.95 * step) & (anti > 0.78)
            c_tight = (md_i < 1.6 * step) & (anti > 0.72)
            c_wide = (md_i < 5.0 * step) & (anti > 0.35)
            c_j_med = md_j < 3.4 * step
            anti_j = -(tj * tang_i[nn_i]).sum(-1)
            gap_sep = 0.5 * (
                ((md_i >= 3.4 * step) & (md_i < 12.5 * step) & (anti > 0.58)).float().sum(1)
                + ((md_j >= 3.4 * step) & (md_j < 12.5 * step) & (anti_j > 0.58)).float().sum(1)
            )
            w_med = c_med.float()
            n_med = w_med.sum(1).clamp_min(1.0)
            n_sub = c_sub.float().sum(1)
            n_tight = c_tight.float().sum(1)
            mean_gap = (md_i * w_med).sum(1) / (n_med * step)
            mean_anti = (anti * w_med).sum(1) / n_med
            mean_ti = th.matmul(w_med, tang_i) / n_med.unsqueeze(1)
            tang_var = 1.0 - mean_ti.norm(dim=-1).clamp(max=1.0)

            prev_c, next_c = c_med.roll(1, dims=1), c_med.roll(-1, dims=1)
            s0 = (c_med & ~prev_c).float().argmax(dim=1)
            e0 = (c_med & ~next_c).float().argmax(dim=1)
            j_s0 = nn_j.gather(1, s0.unsqueeze(1)).squeeze(1)
            j_e0 = nn_j.gather(1, e0.unsqueeze(1)).squeeze(1)
            c1 = (tang_i[(s0 - 5) % len_i] * tj[th.arange(km, device=device), (j_s0 + 5) % len_j]).sum(-1)
            c2 = (tang_i[(e0 + 5) % len_i] * tj[th.arange(km, device=device), (j_e0 - 5) % len_j]).sum(-1)

            lt_sim = (pi["lt"][None] * pj["lt"][nn_j]).sum(-1)
            mean_lt = (lt_sim * w_med).sum(1) / n_med
            max_lt = lt_sim.masked_fill(~c_med, -1.0).amax(dim=1)
            slt, _ = lt_sim.masked_fill(~c_med, -2.0).sort(dim=1, descending=True)
            k25 = (n_med * 0.25).long().clamp(min=1, max=len_i)
            idx_r = th.arange(len_i, device=device)[None] < k25[:, None]
            top25_lt = (slt * idx_r.float()).sum(1) / k25.float()

            wn = w_med.unsqueeze(-1) * nrm_i[None]
            cov_n = th.matmul(wn.transpose(1, 2), nrm_i[None].expand(km, -1, -1))
            tr_n = cov_n[:, 0, 0] + cov_n[:, 1, 1]
            det_n = (cov_n[:, 0, 0] * cov_n[:, 1, 1] - cov_n[:, 0, 1].square()).clamp_min(0.0)
            lam_min = 0.5 * (tr_n - (tr_n.square() - 4.0 * det_n).clamp_min(0.0).sqrt())
            curv2_p = (-pi["curv2"][None] * pj["curv2"][nn_j] * w_med).sum(1) / n_med
            curv5_p = (-pi["curv5"][None] * pj["curv5"][nn_j] * w_med).sum(1) / n_med

            lp_j = pj["lp"][nn_j]
            lp_sim = (pi["lp"][None] * lp_j).sum(-1)
            mean_lp = (lp_sim * w_med).sum(1) / n_med
            slp, _ = lp_sim.masked_fill(~c_med, -2.0).sort(dim=1, descending=True)
            top25_lp = (slp * idx_r.float()).sum(1) / k25.float()
            max_lp = slp[:, 0].clamp_min(-1.0)
            ci_bar = (w_med.unsqueeze(-1) * pi["lp"][None]).sum(1, keepdim=True) / n_med[:, None, None]
            cj_bar = (w_med.unsqueeze(-1) * lp_j).sum(1, keepdim=True) / n_med[:, None, None]
            di = (pi["lp"][None] - ci_bar) * w_med.unsqueeze(-1)
            dj = (lp_j - cj_bar) * w_med.unsqueeze(-1)
            prof_corr = (di * dj).sum(dim=(1, 2)) / (di.flatten(1).norm(dim=1) * dj.flatten(1).norm(dim=1) + 1e-4)
            mean_lz = ((pi["lz"][None] * pj["lz"][nn_j]).sum(-1) * w_med).sum(1) / n_med

            f1 = th.stack((
                n_tight / 30.0, n_med / 30.0, c_wide.float().sum(1) / 30.0,
                th.log1p(n_tight) / 4.0, th.log1p(n_med) / 4.0,
                n_med / min(len_i, len_j), n_med / max(len_i, len_j),
                (c_j_med.float().sum(1) - n_med).abs() / n_med,
                mean_gap, mean_anti, tang_var * 4.0, (tang_var * n_med) / 12.0,
                th.maximum(c1, c2).clamp_min(0.0), th.minimum(c1, c2).clamp_min(0.0),
                ((c1 > 0.88).float() + (c2 > 0.88).float()),
                ov_c * 20.0, sp_c.clamp(max=1.15), F.relu(sp_c.clamp(max=1.05) - 0.995) * 20.0,
                mean_lt, top25_lt, max_lt, mean_lt - bg_lt,
                th.full((km,), glob_c_sim, device=device), th.full((km,), glob_n_sim, device=device),
            ), dim=-1)

            f2 = th.stack((
                n_sub / 25.0, n_tight / 30.0, n_med / 30.0, c_wide.float().sum(1) / 30.0,
                th.log1p(n_tight) / 4.0, th.log1p(n_med) / 4.0, (n_med * step) * 4.0,
                n_sub / n_med, n_tight / n_med, n_med / min(len_i, len_j), n_med / max(len_i, len_j),
                (c_j_med.float().sum(1) - n_med).abs() / n_med, gap_sep / 15.0, gap_sep / n_med,
                mean_gap, mean_anti, th.log1p(lam_min) / 2.5, curv2_p * 10.0, curv5_p * 10.0,
                ov_c * 20.0, mean_lp, top25_lp, max_lp, mean_lp - bg_lp, prof_corr,
                mean_lz, mean_lz - bg_lz,
                th.full((km,), glob_c_sim, device=device), th.full((km,), glob_p_sim, device=device),
            ), dim=-1)
            all_r.append(rc); all_t.append(tc); all_f1.append(f1); all_f2.append(f2)

        if not all_r:
            return None
        return dict(R=th.cat(all_r, 0), t=th.cat(all_t, 0), f1=th.cat(all_f1, 0), f2=th.cat(all_f2, 0))

    @th.no_grad()
    def align_pieces(self, valid_pred, puzzle, device, top_k=20, conf_thresh=0.20, anchor_thresh=0.90, beam_w=16):
        if not bool(self.has_pair_head.item()):
            return valid_pred
        pieces, _ = puzzle
        m_count = len(pieces)
        if m_count <= 1 or not all("local_texture_feats" in p for p in pieces):
            return valid_pred

        tok_lens = [top_k] * m_count
        parts = valid_pred.T.to(device).split(tok_lens)
        t_diff = th.stack([pt.mean(0)[:2] for pt in parts])
        r_diff = th.stack([F.normalize(pt.mean(0)[2:], dim=0, eps=1e-4) for pt in parts])

        prepped = self._prepare_pieces(pieces, device)
        step = prepped[0]["step"]
        diff_w_pts, diff_w_tang, diff_w_polys = [], [], []
        for idx in range(m_count):
            rm = th.stack((r_diff[idx, 0], r_diff[idx, 1], -r_diff[idx, 1], r_diff[idx, 0])).reshape(2, 2)
            diff_w_pts.append(prepped[idx]["pts"] @ rm + t_diff[idx])
            diff_w_tang.append(prepped[idx]["tang"] @ rm)
            diff_w_polys.append(prepped[idx]["poly"] @ rm + t_diff[idx])

        locked_count, max_diff_ov = 0, 0.0
        for i in range(m_count):
            has_lock = False
            for j in range(m_count):
                if i == j:
                    continue
                if j > i:
                    int_jw = prepped[j]["int_pts"] @ th.stack(
                        (r_diff[j, 0], r_diff[j, 1], -r_diff[j, 1], r_diff[j, 0])
                    ).reshape(2, 2) + t_diff[j]
                    max_diff_ov = max(max_diff_ov, _inside_polygon(int_jw, diff_w_polys[i]).float().mean().item())
                dm = th.cdist(diff_w_pts[i], diff_w_pts[j])
                md, nn_j = dm.min(dim=-1)
                if ((md < 5.5 * step) & (-(diff_w_tang[i] * diff_w_tang[j][nn_j]).sum(-1) > 0.50)).sum().item() >= 5:
                    has_lock = True
            if has_lock:
                locked_count += 1
        if locked_count >= max(1 if m_count == 2 else 2, math.ceil(0.60 * m_count)) and max_diff_ov < 0.04:
            return valid_pred

        adj_cands = {m_idx: {} for m_idx in range(m_count)}
        use_bidir = m_count <= 26
        pair_cap = 1536 if use_bidir else 512
        keep_k = 32 if use_bidir else 8
        eff_beam = beam_w if use_bidir else min(beam_w, 6)
        for i in range(m_count):
            for j in range(i + 1, m_count):
                sub_j = prepped[j]["sub_pts"]
                res_ij = self._score_piece_pair(prepped[i], prepped[j], device, max_cands=pair_cap)
                res_ji = self._score_piece_pair(prepped[j], prepped[i], device, max_cands=pair_cap) if use_bidir else None
                if res_ij is None and res_ji is None:
                    continue
                cand_r, cand_t, cand_s = [], [], []
                r4 = t4 = s4 = None
                if res_ij is not None:
                    s_ij = self.pair_mlp_1(res_ij["f1"]).squeeze(-1)
                    s_2_ij = self.pair_mlp_2((res_ij["f2"] - self.pair_feat_mean) / self.pair_feat_std).squeeze(-1)
                    r1, t1, s1 = _filter_pose_hypotheses(res_ij["R"], res_ij["t"], s_ij, sub_j, max_keep=40, dist_thr=0.015)
                    r4, t4, s4 = _filter_pose_hypotheses(res_ij["R"], res_ij["t"], s_2_ij, sub_j, max_keep=45, dist_thr=0.017)
                    cand_r.append(r1); cand_t.append(t1); cand_s.append(s1)
                if res_ji is not None:
                    s_ji = self.pair_mlp_1(res_ji["f1"]).squeeze(-1)
                    r_inv = res_ji["R"].transpose(1, 2)
                    t_inv = -th.matmul(res_ji["t"].unsqueeze(1), r_inv).squeeze(1)
                    r2, t2, s2 = _filter_pose_hypotheses(r_inv, t_inv, s_ji, sub_j, max_keep=40, dist_thr=0.015)
                    cand_r.append(r2); cand_t.append(t2); cand_s.append(s2)

                if len(cand_r) == 2:
                    w1 = th.matmul(sub_j[None].expand(len(cand_s[0]), -1, -1), cand_r[0]) + cand_t[0][:, None, :]
                    w2 = th.matmul(sub_j[None].expand(len(cand_s[1]), -1, -1), cand_r[1]) + cand_t[1][:, None, :]
                    d12 = (w1[:, None, :, :] - w2[None, :, :, :]).norm(dim=-1).mean(-1)
                    m1, ix2 = d12.min(1); m2, ix1 = d12.min(0)
                    s1_b = th.where(m1 < 0.018, 0.5 * (cand_s[0] + cand_s[1][ix2]) + 0.45, cand_s[0] - 0.35)
                    s2_b = th.where(m2 < 0.018, 0.5 * (cand_s[1] + cand_s[0][ix1]) + 0.45, cand_s[1] - 0.35)
                    rc_u, tc_u, sc_u = th.cat((cand_r[0], cand_r[1]), 0), th.cat((cand_t[0], cand_t[1]), 0), th.cat((s1_b, s2_b), 0)
                else:
                    rc_u, tc_u, sc_u = cand_r[0], cand_t[0], cand_s[0]

                if r4 is not None:
                    wu = th.matmul(sub_j[None].expand(len(sc_u), -1, -1), rc_u) + tc_u[:, None, :]
                    w4 = th.matmul(sub_j[None].expand(len(s4), -1, -1), r4) + t4[:, None, :]
                    mu4, ix4 = (wu[:, None, :, :] - w4[None, :, :, :]).norm(dim=-1).mean(-1).min(1)
                    sc_u = sc_u + th.where(mu4 < 0.020, 0.35 * s4[ix4], th.full_like(sc_u, -0.3))

                r_ij, t_ij, s_ij = _filter_pose_hypotheses(rc_u, tc_u, sc_u, sub_j, max_keep=keep_k, dist_thr=0.017)
                if not use_bidir and float(s_ij[0].item()) < -0.5:
                    continue
                adj_cands[i][j] = (r_ij, t_ij, s_ij)
                r_ji = r_ij.transpose(1, 2)
                adj_cands[j][i] = (r_ji, -th.matmul(t_ij.unsqueeze(1), r_ji).squeeze(1), s_ij)

        largest = int(np.argmax([p["area"] for p in prepped]))
        seeds = [0] if largest == 0 else [0, largest]
        best_overall = None
        for root in seeds:
            beam = [(0.0, {root: (th.eye(2, device=device), th.zeros(2, device=device))}, {root: 99.0})]
            for _ in range(m_count - 1):
                proposals = []
                for cum_sc, placed, confs in beam:
                    w_polys = {u: prepped[u]["poly"] @ placed[u][0] + placed[u][1] for u in placed}
                    w_pts = {u: prepped[u]["pts"] @ placed[u][0] + placed[u][1] for u in placed}
                    w_tang = {u: prepped[u]["tang"] @ placed[u][0] for u in placed}
                    w_int = {u: prepped[u]["int_pts"] @ placed[u][0] + placed[u][1] for u in placed}
                    u_boxes = {u: (w_polys[u].amin(0), w_polys[u].amax(0)) for u in placed}
                    cat_poly = th.cat(list(w_polys.values()), 0)
                    cur_min, cur_max = cat_poly.amin(0), cat_poly.amax(0)
                    has_0 = 0 in placed
                    r0_inv = placed[0][0].T if has_0 else None
                    if has_0:
                        c0 = cat_poly @ r0_inv
                        min0, max0 = c0.amin(0), c0.amax(0)
                    for v in [x for x in range(m_count) if x not in placed]:
                        v_rts, v_bsc, v_src = [], [], []
                        for u in placed:
                            if v in adj_cands[u]:
                                r_uv, t_uv, s_uv = adj_cands[u][v]
                                ru, tu = placed[u]
                                v_rts.append((th.matmul(r_uv, ru), th.matmul(t_uv, ru) + tu))
                                v_bsc.append(s_uv); v_src.extend([u] * len(s_uv))
                        if not v_rts:
                            continue
                        r_vw = th.cat([x[0] for x in v_rts], 0)
                        t_vw = th.cat([x[1] for x in v_rts], 0)
                        b_sc = th.cat(v_bsc, 0)
                        kc = len(b_sc)
                        poly_vw = th.matmul(prepped[v]["poly"][None].expand(kc, -1, -1), r_vw) + t_vw[:, None, :]
                        pvw_min, pvw_max = poly_vw.amin(1), poly_vw.amax(1)
                        ok_m = (th.maximum(cur_max[None], pvw_max) - th.minimum(cur_min[None], pvw_min)).norm(dim=-1) < 1.43
                        if has_0:
                            pv0 = th.matmul(poly_vw, r0_inv)
                            ok_m = ok_m & ((th.maximum(max0[None], pv0.amax(1)) - th.minimum(min0[None], pv0.amin(1))).amax(-1) < 1.03)
                        elif v == 0:
                            rinv = r_vw.transpose(1, 2)
                            c_in0 = th.matmul(cat_poly[None].expand(kc, -1, -1), rinv)
                            p_in0 = th.matmul(poly_vw, rinv)
                            ok_m = ok_m & ((th.maximum(c_in0.amax(1), p_in0.amax(1)) - th.minimum(c_in0.amin(1), p_in0.amin(1))).amax(-1) < 1.03)
                        ok_idx = ok_m.nonzero().squeeze(-1)
                        if ok_idx.numel() == 0:
                            continue
                        ko = len(ok_idx)
                        r_ok, t_ok = r_vw[ok_idx], t_vw[ok_idx]
                        p_min_ok, p_max_ok = pvw_min[ok_idx], pvw_max[ok_idx]
                        int_vw = th.matmul(prepped[v]["int_pts"][None].expand(ko, -1, -1), r_ok) + t_ok[:, None, :]
                        max_ov_ok = th.zeros(ko, device=device)
                        for u in placed:
                            ub0, ub1 = u_boxes[u]
                            if bool(((p_max_ok[:, 0] < ub0[0]) | (p_min_ok[:, 0] > ub1[0])
                                     | (p_max_ok[:, 1] < ub0[1]) | (p_min_ok[:, 1] > ub1[1])).all()):
                                continue
                            ov1 = _inside_polygon(int_vw, w_polys[u]).float().mean(dim=1)
                            u_in_v = th.matmul(w_int[u][None] - t_ok[:, None, :], r_ok.transpose(1, 2))
                            ov2 = _inside_polygon(u_in_v, prepped[v]["poly"]).float().mean(dim=1)
                            max_ov_ok = th.maximum(max_ov_ok, th.maximum(ov1, ov2))
                        sub_ok = (max_ov_ok < 0.042).nonzero().squeeze(-1)
                        if sub_ok.numel() == 0:
                            continue
                        vc = ok_idx[sub_ok]
                        max_ov_vc = max_ov_ok[sub_ok]
                        vc_list = vc.tolist()
                        v_src_vc = [v_src[ik] for ik in vc_list]
                        pts_vw = th.matmul(prepped[v]["pts"][None].expand(len(vc), -1, -1), r_vw[vc]) + t_vw[vc, None, :]
                        tang_vw = th.matmul(prepped[v]["tang"][None].expand(len(vc), -1, -1), r_vw[vc])
                        sub_vw = th.matmul(prepped[v]["sub_pts"][None].expand(len(vc), -1, -1), r_vw[vc]) + t_vw[vc, None, :]
                        vc_min, vc_max = p_min_ok[sub_ok], p_max_ok[sub_ok]
                        pad_b = max(4.0 * step, 0.045)
                        p_bonus = th.zeros(len(vc), device=device)
                        for u in placed:
                            if all(s == u for s in v_src_vc):
                                continue
                            ub0, ub1 = u_boxes[u]
                            if bool(((vc_max[:, 0] + pad_b < ub0[0]) | (vc_min[:, 0] - pad_b > ub1[0])
                                     | (vc_max[:, 1] + pad_b < ub0[1]) | (vc_min[:, 1] - pad_b > ub1[1])).all()):
                                continue
                            ns = th.tensor([s != u for s in v_src_vc], device=device)
                            dm = th.cdist(pts_vw, w_pts[u][None].expand(len(vc), -1, -1))
                            md, nn_u = dm.min(dim=-1)
                            anti = -(tang_vw * w_tang[u][nn_u]).sum(-1)
                            sh = ((md < 3.5 * step) & (anti > 0.55)).float().sum(1)
                            clash = ((md < 2.2 * step) & (anti < -0.2)).float().sum(1)
                            cyc = th.zeros(len(vc), device=device)
                            if v in adj_cands[u]:
                                ruv_c, tuv_c, suv_c = adj_cands[u][v]
                                ru, tu = placed[u]
                                rw_c = th.matmul(ruv_c, ru); tw_c = th.matmul(tuv_c, ru) + tu
                                wc = th.matmul(prepped[v]["sub_pts"][None].expand(len(suv_c), -1, -1), rw_c) + tw_c[:, None, :]
                                pd = (sub_vw[:, None, :, :] - wc[None, :, :, :]).norm(dim=-1).mean(-1)
                                cm = pd < 0.022
                                if cm.any():
                                    bs = suv_c[None].expand(len(vc), -1).masked_fill(~cm, -10.0).amax(1)
                                    cyc = th.where(cm.any(1), (bs + 2.2).clamp_min(0.4), th.zeros_like(bs))
                            p_bonus += th.where(ns, th.where(sh >= 5, 3.2 + 0.15 * sh.clamp(max=40.0) + cyc, th.zeros_like(sh)) - 0.30 * clash, th.zeros_like(sh))
                        w_area = 1.0 + 1.5 * (prepped[v]["area"] / max(prepped[largest]["area"], 1e-5))
                        step_sc = b_sc[vc] * w_area + p_bonus - max_ov_vc * 25.0
                        tot_sc = cum_sc + step_sc
                        ord_c = tot_sc.argsort(descending=True).tolist()
                        step_sc_l, tot_sc_l = step_sc.tolist(), tot_sc.tolist()
                        r00_l, r01_l = r_vw[vc, 0, 0].tolist(), r_vw[vc, 0, 1].tolist()
                        tx_l, ty_l = t_vw[vc, 0].tolist(), t_vw[vc, 1].tolist()
                        seen_v, kept = set(), 0
                        min_req = -99.0 if m_count == 2 else conf_thresh
                        for io in ord_c:
                            if step_sc_l[io] < min_req:
                                break
                            ic = vc_list[io]
                            av = math.atan2(r01_l[io], r00_l[io])
                            kv = (int(round(av / 0.09)), int(round(tx_l[io] / 0.02)), int(round(ty_l[io] / 0.02)))
                            if kv in seen_v:
                                continue
                            seen_v.add(kv)
                            npl = dict(placed); npl[v] = (r_vw[ic], t_vw[ic])
                            ncf = dict(confs); ncf[v] = min(confs[v_src_vc[io]], step_sc_l[io])
                            proposals.append((tot_sc_l[io], npl, ncf))
                            kept += 1
                            if kept >= 4:
                                break
                if not proposals:
                    break
                proposals.sort(key=lambda x: x[0], reverse=True)
                beam = proposals[:eff_beam]
            sc_b, pl_b, cf_b = beam[0]
            rank_b = sc_b + (2.5 if (0 in cf_b and cf_b[0] >= anchor_thresh) else 0.0)
            if best_overall is None or rank_b > best_overall[0]:
                best_overall = (rank_b, pl_b, cf_b)

        _, pl, cf = best_overall
        use_0 = 0 in pl and cf.get(0, 0.0) >= anchor_thresh
        r_align = pl[0][0].T if use_0 else th.eye(2, device=device)
        final_rt, c_polys = {}, []
        for m_idx in pl:
            if m_idx == 0 and not use_0:
                continue
            rm = pl[m_idx][0] @ r_align
            tm = pl[m_idx][1] @ r_align
            final_rt[m_idx] = (rm, tm)
            c_polys.append(prepped[m_idx]["poly"] @ rm + tm)
        if c_polys:
            cat_c = th.cat(c_polys, 0)
            bc = 0.5 * (cat_c.amin(0) + cat_c.amax(0))
            for m_idx in list(final_rt.keys()):
                final_rt[m_idx] = (final_rt[m_idx][0], final_rt[m_idx][1] - bc)

        occ_polys = [prepped[m_idx]["poly"] @ final_rt[m_idx][0] + final_rt[m_idx][1] for m_idx in final_rt]
        for m_idx in range(m_count):
            if m_idx in final_rt:
                continue
            rm = (th.eye(2, device=device) if m_idx == 0
                  else th.stack((r_diff[m_idx, 0], r_diff[m_idx, 1], -r_diff[m_idx, 1], r_diff[m_idx, 0])).reshape(2, 2))
            tm = (0.45 * t_diff[m_idx]).clamp(-0.28, 0.28)
            placed_ok = not any(_inside_polygon(prepped[m_idx]["int_pts"] @ rm + tm, op).any() for op in occ_polys)
            if not placed_ok:
                for rad in (0.18, 0.28, 0.36):
                    for ai in range(12):
                        th_a = 2.0 * math.pi * ai / 12.0
                        ct = th.tensor([rad * math.cos(th_a), rad * math.sin(th_a)], device=device)
                        if not any(_inside_polygon(prepped[m_idx]["int_pts"] @ rm + ct, op).any() for op in occ_polys):
                            tm = ct; placed_ok = True; break
                    if placed_ok:
                        break
            final_rt[m_idx] = (rm, tm)
            occ_polys.append(prepped[m_idx]["poly"] @ rm + tm)

        out = valid_pred.clone()
        offset = 0
        for m_idx, ln in enumerate(tok_lens):
            out[0, offset:offset + ln] = float(final_rt[m_idx][1][0].item())
            out[1, offset:offset + ln] = float(final_rt[m_idx][1][1].item())
            out[2, offset:offset + ln] = float(final_rt[m_idx][0][0, 0].item())
            out[3, offset:offset + ln] = float(final_rt[m_idx][0][0, 1].item())
            offset += ln
        return out