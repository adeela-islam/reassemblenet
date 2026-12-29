import torch.nn as nn
import torch
from .GCN import GCN
from .Transformer_GNN import Transformer_GNN
from .pooling import TopKPooling
from torchvision.transforms.functional import rotate
import torch_geometric
from torch_geometric.nn import aggr


class ClampToOneSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        # In the forward pass, output a tensor full of ones
        return torch.ones_like(input)
    
    @staticmethod
    def backward(ctx, grad_output):
        # In the backward pass, pass the gradient through unchanged.
        # (This is one common STE strategy; you can customize it as needed.)
        return grad_output


class Transformer_student(nn.Module):
    """
    This model contain the GNN backbone and the final MLP for the keypoints selection task.


    Args:
        nn (_type_): _description_
    """
    def __init__(
        self,
        input_channels=3,
        output_channels=128,
        hidden_channels=3,
        n_layers=2,
        min_score = None,
        ratio = 0.1,
        #virt_nodes=4,
        ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.ratio = ratio
        self.min_score = min_score
        self.hidden_channels = hidden_channels


        #if architecture == "transformer":
        self.gnn_backbone1 = Transformer_GNN(
                self.hidden_channels,
                n_layers=n_layers,
                hidden_dim=self.hidden_channels* 8,
                heads=8,
                output_size=self.hidden_channels,
            )
        # self.gnn_backbone2 = Transformer_GNN(
        #         self.hidden_channels * 8,
        #         n_layers=n_layers,
        #         hidden_dim=self.hidden_channels * 8,
        #         heads=8,
        #         output_size=self.hidden_channels,
        #     )
        # self.gnn_backbone = GCN(
        #         self.input_channels,
        #         hidden_dim=32 * 8,
        #         output_size=self.input_channels,
        #     )
        self.TopKPooling = TopKPooling(self.hidden_channels, ratio=self.ratio, min_score=self.min_score)

        # self.sum_aggr =aggr.SumAggregation()

        
        # self.final_mlp = nn.Sequential(
        #     nn.Linear(self.hidden_channels, self.output_channels)#,
        #     #nn.ReLU(),
        #     #nn.Linear(32, input_channels),
        #     #nn.ReLU()
        # )
        self.mlp = nn.Sequential(
            nn.Linear(self.input_channels, 32),
            #nn.ReLU(),
            #nn.Linear(32, self.hidden_channels),
        )


        
    def forward(self, xy_pos, edge_index, batch, gated_keypoints=False):
        # MLP
        combined_feats = self.mlp(xy_pos) # da modificare
        
        
        # Transform with all the connections
        feats, _ = self.gnn_backbone1(x=combined_feats, batch=batch, edge_index=edge_index)

        #feats, _ = self.gnn_backbone2(x=feats, batch=batch, edge_index=edge_index)


        # Pooling
        feats, edge_index, _, batch, nodes, score = self.TopKPooling(
            feats, edge_index, None, batch, rank_raw=gated_keypoints)
        if gated_keypoints:
            return feats, nodes, score, edge_index, batch


        clamped_score = ClampToOneSTE.apply(score.view(-1, 1))
        xy_pos = xy_pos * clamped_score  # This multiplies by ones in the forward pass.
        x = xy_pos[nodes]

      
        return x, nodes, score, edge_index, batch #attentions


class K_Point_Selector(nn.Module):
    def __init__(
        self,
        max_num_pieces, 
        input_channels=3,
        output_channels=128,
        hidden_channels=3,
        n_layers=2,
        min_score = None,
        ratio = 0.1,
        freeze_backbone=True,
        backbone_weights_path=None,
        gated_keypoints=True,
        #virt_nodes=4,
        ) -> None:

        super(K_Point_Selector, self).__init__()

        # load the weight of the backbone
        self.nets = Transformer_student(input_channels, output_channels, hidden_channels, n_layers, min_score, ratio)
        if backbone_weights_path:
            sd = torch.load(backbone_weights_path, map_location="cpu", weights_only=True)
            if "selector" in sd and isinstance(sd["selector"], dict):
                sd = sd["selector"]
            sd = {k.removeprefix("nets."): v for k, v in sd.items()}
            self.nets.load_state_dict(sd)
            print(f"Loaded weights from {backbone_weights_path}")
        # Freeze the backbone if not trainable
        if freeze_backbone:
            for param in self.nets.parameters():
                param.requires_grad = False
            print("Backbone model frozen.")
        self.max_num_pieces = max_num_pieces
        self.ratio = ratio
        self.gated_keypoints = gated_keypoints
        self.last_gated_feats = None

    def forward(self, x, lengths=None):
        if lengths is not None:
            counts = torch.tensor(lengths, device=x.device)
            batch = torch.arange(len(lengths), device=x.device).repeat_interleave(
                counts, output_size=x.size(0))
            edges = counts.square()
            edge_count = sum(n * n for n in lengths)
            graph = torch.arange(len(lengths), device=x.device).repeat_interleave(
                edges, output_size=edge_count)
            local = torch.arange(edge_count, device=x.device) - (edges.cumsum(0) - edges)[graph]
            size = counts[graph]
            offset = (counts.cumsum(0) - counts)[graph]
            edge_index = torch.stack((local // size, local % size)) + offset
            selected, nodes, scores, edge_idx_out, new_batch = self.nets(
                x.float(), edge_index.long(), batch.long(), gated_keypoints=self.gated_keypoints)
            if isinstance(self.ratio, int) and nodes.numel() == len(lengths) * self.ratio:
                grouped = nodes.view(len(lengths), self.ratio)
                order = grouped.argsort(dim=1)
                perm = (order + torch.arange(len(lengths), device=x.device)[:, None] * self.ratio).reshape(-1)
                nodes = nodes[perm]
                selected = selected[perm]
                scores = scores[perm]
            self.last_gated_feats = selected if self.gated_keypoints else None
            return x[nodes], nodes, scores, edge_idx_out, new_batch, batch

        B, K, features = x.size()
        T = K//self.max_num_pieces # number of keypoints for each singular graph
        batch_size = B * self.max_num_pieces  # Total number of singular graphs 

        x_flat = x.reshape(batch_size*T, features).to(x.device, dtype=torch.float)
        batch = torch.arange(batch_size, device=x.device, dtype=torch.long).repeat_interleave(T)
        edge_index = torch.cartesian_prod(
            torch.arange(T, device=x.device), torch.arange(T, device=x.device)
        ).T.repeat(1, batch_size)
        offset = (torch.arange(batch_size, device=x.device) * T).repeat_interleave(T * T).repeat(2, 1)
        edge_index = (edge_index + offset).long()

        gated_out, nodes, score, edge_idx_out, new_batch = self.nets(
            x_flat, edge_index, batch, gated_keypoints=self.gated_keypoints)
        if isinstance(self.ratio, int) and nodes.numel() == batch_size * self.ratio:
            grouped = nodes.view(batch_size, self.ratio)
            order = grouped.argsort(dim=1)
            perm = (order + torch.arange(batch_size, device=x.device)[:, None] * self.ratio).reshape(-1)
            nodes = nodes[perm]
            gated_out = gated_out[perm]
        self.last_gated_feats = gated_out.view(B, self.max_num_pieces * self.ratio, -1) if self.gated_keypoints else None
        x_sel = x_flat[nodes]
        return x_sel, nodes, score, edge_idx_out, new_batch, batch
    



