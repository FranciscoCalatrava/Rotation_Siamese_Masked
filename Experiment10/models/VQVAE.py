import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from Experiment3.utils.OrientationScenarios import QuaternionHelpers



class VectorQuantizer(nn.Module):
    """
    Discretization bottleneck part of the VQ-VAE.

    Inputs:
    - n_e : number of embeddings
    - e_dim : dimension of embedding
    - beta : commitment cost used in loss term, beta * ||z_e(x)-sg[e]||^2
    """

    def __init__(self, n_e, e_dim, beta):
        super(VectorQuantizer, self).__init__()
        self.n_e = n_e
        self.e_dim = e_dim
        self.beta = beta

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

    def forward(self, z):
        """
        Inputs the output of the encoder network z and maps it to a discrete 
        one-hot vector that is the index of the closest embedding vector e_j

        z (continuous) -> z_q (discrete)

        z.shape = (batch, channel, height, width)

        quantization pipeline:

            1. get encoder input (B,C,H,W)
            2. flatten input to (B*H*W,C)

        """
        device = z.device
        # reshape z -> (batch, height, width, channel) and flatten
        z = z.permute(0, 2, 3, 1).contiguous()
        z_flattened = z.view(-1, self.e_dim)
        # distances from z to embeddings e_j (z - e)^2 = z^2 + e^2 - 2 e * z

        d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight**2, dim=1) - 2 * \
            torch.matmul(z_flattened, self.embedding.weight.t())

        # find closest encodings
        min_encoding_indices = torch.argmin(d, dim=1).unsqueeze(1)
        min_encodings = torch.zeros(
            min_encoding_indices.shape[0], self.n_e).to(device)
        min_encodings.scatter_(1, min_encoding_indices, 1)

        # get quantized latent vectors
        z_q = torch.matmul(min_encodings, self.embedding.weight).view(z.shape)

        # compute loss for embedding
        loss = torch.mean((z_q.detach()-z)**2) + self.beta * torch.mean((z_q - z.detach()) ** 2)

        # preserve gradients
        z_q = z + (z_q - z).detach()

        # perplexity
        e_mean = torch.mean(min_encodings, dim=0)
        perplexity = torch.exp(-torch.sum(e_mean * torch.log(e_mean + 1e-10)))

        # reshape back to match original input shape
        z_q = z_q.permute(0, 3, 1, 2).contiguous()

        return loss, z_q, perplexity, min_encodings, min_encoding_indices


class ResidualLayer1D(nn.Module):
    """
    1D version of the residual layer
    in_dim: input channels
    h_dim:  output channels
    res_h_dim: hidden channels in the residual block
    """

    def __init__(self, in_dim, h_dim, res_h_dim):
        super().__init__()
        self.res_block = nn.Sequential(
            nn.ReLU(),
            nn.Conv1d(in_dim, res_h_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv1d(res_h_dim, h_dim, kernel_size=1, stride=1, bias=False)
        )

    def forward(self, x):
        return x + self.res_block(x)

class ResidualStack1D(nn.Module):
    """
    Stack of 1D residual layers
    """

    def __init__(self, in_dim, h_dim, res_h_dim, n_res_layers):
        super().__init__()
        self.stack = nn.ModuleList([
            ResidualLayer1D(in_dim, h_dim, res_h_dim)
            for _ in range(n_res_layers)
        ])

    def forward(self, x):
        for layer in self.stack:
            x = layer(x)
        return F.relu(x)


class Decoder1D(nn.Module):
    """
    p_phi(x|z) for 1D signals: reconstruct x from latent z
    """

    def __init__(self, in_dim, h_dim, n_res_layers, res_h_dim, out_dim):
        super().__init__()
        kernel = 4
        stride = 2

        self.inverse_conv_stack = nn.Sequential(
            nn.ConvTranspose1d(
                in_dim, h_dim, kernel_size=kernel - 1,
                stride=stride - 1, padding=1
            ),
            nn.ReLU(),
            ResidualStack1D(h_dim, h_dim, res_h_dim, n_res_layers),
            nn.ConvTranspose1d(h_dim, h_dim // 2,
                               kernel_size=kernel, stride=stride, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(h_dim // 2, out_dim,
                               kernel_size=kernel-1, stride=1, padding=1)
        )

    def forward(self, x):
        # x: (B, in_dim, T_latent=32)
        # out: (B, 3, 128)
        return self.inverse_conv_stack(x)
class Encoder1D(nn.Module):
    """
    q_theta(z|x) for 1D signals: x ∈ R^{B × in_dim × T}
    e.g. in_dim=3, T=128
    """

    def __init__(self, in_dim, h_dim, n_res_layers, res_h_dim):
        super().__init__()
        kernel = 4
        stride = 2

        self.conv_stack = nn.Sequential(
            nn.Conv1d(in_dim, h_dim // 2, kernel_size=kernel,
                      stride=stride, padding=1),
            nn.ReLU(),
            nn.Conv1d(h_dim // 2, h_dim, kernel_size=kernel,
                      stride=stride, padding=1),
            nn.ReLU(),
            nn.Conv1d(h_dim, h_dim, kernel_size=kernel - 1,
                      stride=stride - 1, padding=1),
            ResidualStack1D(h_dim, h_dim, res_h_dim, n_res_layers)
        )

    def forward(self, x):
        # x: (B, in_dim=3, T=128)
        # out: (B, h_dim, T_latent=32) for the parameters of q(z|x)
        return self.conv_stack(x)
class VQVAE(nn.Module):
    def __init__(
        self,
        h_dim,
        res_h_dim,
        n_res_layers,
        n_embeddings,
        embedding_dim,
        beta,
        num_classes=None,               # <--- add this
        save_img_embedding_map=False
    ):
        super(VQVAE, self).__init__()
        # encode signal into continuous latent space
        self.encoder = Encoder1D(3, h_dim, n_res_layers, res_h_dim)
        self.pre_quantization_conv = nn.Conv1d(
            h_dim, embedding_dim, kernel_size=1, stride=1
        )
        # discretization bottleneck
        self.vector_quantization = VectorQuantizer(
            n_embeddings, embedding_dim, beta
        )
        # decoder
        self.decoder = Decoder1D(embedding_dim, h_dim, n_res_layers, res_h_dim)

        # optional classification head for HAR
        self.num_classes = num_classes
        if num_classes is not None:
            self.classifier = nn.Sequential(
                nn.AdaptiveAvgPool1d(1),      # (B, C, T) -> (B, C, 1)
                nn.Flatten(start_dim=1),      # (B, C, 1) -> (B, C)
                nn.Linear(embedding_dim, num_classes)
            )
        else:
            self.classifier = None

        if save_img_embedding_map:
            self.img_to_embedding_map = {i: [] for i in range(n_embeddings)}
        else:
            self.img_to_embedding_map = None

    def forward(self, x, verbose=False):
        """
        If self.classifier is not None, returns:
            embedding_loss, x_hat, perplexity, logits
        Else:
            embedding_loss, x_hat, perplexity, None
        """
        # encode
        z_e = self.encoder(x)                   # (B, h_dim, T_latent)
        z_e = self.pre_quantization_conv(z_e)   # (B, embedding_dim, T_latent)

        # VQ needs 4D: (B, C, H, W). We use H=1, W=T_latent
        z_e_2d = z_e.unsqueeze(2)               # (B, C, 1, T_latent)
        embedding_loss, z_q, perplexity, _, _ = self.vector_quantization(z_e_2d)

        # decode
        z_q_1d = z_q.squeeze(2)                 # (B, embedding_dim, T_latent)
        x_hat = self.decoder(z_q_1d)

        # classification
        logits = None
        if self.classifier is not None:
            logits = self.classifier(z_q_1d)    # (B, num_classes)

        if verbose:
            print('original data shape:', x.shape)
            print('encoded data shape:', z_e.shape)
            print('quantized shape:', z_q_1d.shape)
            print('recon data shape:', x_hat.shape)
            if logits is not None:
                print('logits shape:', logits.shape)
            assert False

        return embedding_loss, x_hat, perplexity, logits


# class QuaternionHead(nn.Module):
#     def __init__(self, embedding_dim_rotation):
#         super().__init__()
        
#         # Temporal feature extraction
#         self.temporal_conv = nn.Sequential(
#             nn.Conv1d(embedding_dim_rotation, 256, kernel_size=5, padding=2),
#             nn.BatchNorm1d(256),
#             nn.ReLU(),
#             nn.Conv1d(256, 256, kernel_size=5, padding=2),
#             nn.BatchNorm1d(256),
#             nn.ReLU(),
#             nn.Conv1d(256, 512, kernel_size=3, padding=1),
#             nn.BatchNorm1d(512),
#             nn.ReLU(),
#         )
        
#         # Attention mechanism to weight important timesteps
#         self.attention = nn.Sequential(
#             nn.Conv1d(512, 128, kernel_size=1),
#             nn.ReLU(),
#             nn.Conv1d(128, 1, kernel_size=1),
#             nn.Softmax(dim=-1)
#         )
        
#         self.mlp = nn.Sequential(
#             nn.Linear(512, 256),
#             nn.LayerNorm(256),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(256, 128),
#             nn.LayerNorm(128),
#             nn.ReLU(),
#             nn.Dropout(0.2),
#             nn.Linear(128, 64),
#             nn.ReLU(),
#             nn.Linear(64, 4)
#         )

    
#     def forward(self, x):
#         """
#         Args:
#             x: (B, embedding_dim_rotation, T)
#         Returns:
#             quat: (B, 4)
#         """
#         # Extract temporal features
#         features = self.temporal_conv(x)  # (B, 512, T)
        
#         # Attention-weighted pooling
#         attn_weights = self.attention(features)  # (B, 1, T)
#         weighted_features = features * attn_weights  # (B, 512, T)
#         pooled = weighted_features.sum(dim=-1)  # (B, 512)
        
#         # Alternative: also add global pooling
#         global_avg = F.adaptive_avg_pool1d(features, 1).squeeze(-1)  # (B, 512)
#         global_max = F.adaptive_max_pool1d(features, 1).squeeze(-1)  # (B, 512)
        
#         # Combine weighted + global features
#         combined = pooled + 0.5 * global_avg + 0.5 * global_max  # (B, 512)
        
#         # Predict quaternion
#         quat = self.mlp(combined)  # (B, 4)
        
#         return quat
    
class QuaternionHead(nn.Module):
    def __init__(self, embedding_dim_rotation, hidden_dim=256):
        super().__init__()

        # A very small temporal conv stack
        self.temporal = nn.Sequential(
            nn.Conv1d(embedding_dim_rotation, 128, kernel_size=5, stride = 2, padding=1),
            nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        # Tiny MLP on the pooled feature
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim*2, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 4),
        )

    def forward(self, x):
        """
        x: (B, C, T)
        """
        h = self.temporal(x)          # (B, hidden_dim, T)
        # global average + max pooling
        avg_pool = h.mean(dim=-1)         # (B, H)
        max_pool = h.amax(dim=-1)         # (B, H)

        pooled = torch.cat([avg_pool, max_pool], dim=-1)  # (B, 2H)

        quat = self.mlp(pooled)           # (B, 4)
        return quat
    
import torch
import torch.nn as nn
import torch.nn.functional as F

class VectorQuantizerEMA(nn.Module):
    def __init__(self, n_e, e_dim, beta, decay=0.99, eps=1e-5):
        super().__init__()
        self.n_e = n_e
        self.e_dim = e_dim
        self.beta = beta
        self.decay = decay
        self.eps = eps

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

        self.register_buffer('ema_cluster_size', torch.zeros(self.n_e))
        self.register_buffer('ema_w', torch.zeros(self.n_e, self.e_dim))

    def forward(self, z):
        device = z.device

        z = z.permute(0, 2, 3, 1).contiguous()
        z_flattened = z.view(-1, self.e_dim)

        d = (
            torch.sum(z_flattened ** 2, dim=1, keepdim=True)
            + torch.sum(self.embedding.weight ** 2, dim=1)
            - 2 * torch.matmul(z_flattened, self.embedding.weight.t())
        )

        min_encoding_indices = torch.argmin(d, dim=1).unsqueeze(1)
        min_encodings = torch.zeros(
            min_encoding_indices.shape[0], self.n_e, device=device
        )
        min_encodings.scatter_(1, min_encoding_indices, 1)

        z_q = torch.matmul(min_encodings, self.embedding.weight)
        z_q = z_q.view(z.shape)

        if self.training:
            with torch.no_grad():
                encodings_sum = min_encodings.sum(0)
                self.ema_cluster_size.mul_(self.decay).add_(encodings_sum, alpha=1.0 - self.decay)

                dw = torch.matmul(min_encodings.t(), z_flattened)
                self.ema_w.mul_(self.decay).add_(dw, alpha=1.0 - self.decay)

                n = self.ema_cluster_size.sum()
                cluster_size = (self.ema_cluster_size + self.eps) / (n + self.n_e * self.eps) * n

                normalized_embeds = self.ema_w / cluster_size.unsqueeze(1)
                self.embedding.weight.data.copy_(normalized_embeds)

        loss = self.beta * torch.mean((z_q.detach() - z) ** 2)
        z_q = z + (z_q - z).detach()

        e_mean = torch.mean(min_encodings, dim=0)
        perplexity = torch.exp(-torch.sum(e_mean * torch.log(e_mean + 1e-10)))

        z_q = z_q.permute(0, 3, 1, 2).contiguous()

        return loss, z_q, perplexity, min_encodings, min_encoding_indices

# class VectorQuantizerEMA(nn.Module):
#     """
#     VQ-VAE vector quantizer with Exponential Moving Average (EMA) updates.

#     Args:
#         n_e   : number of embeddings
#         e_dim : dimension of embedding
#         beta  : commitment cost
#         decay : EMA decay for codebook updates (e.g. 0.99 or 0.999)
#         eps   : small value to avoid division by zero
#     """

#     def __init__(self, n_e, e_dim, beta, decay=0.99, eps=1e-5):
#         super().__init__()
#         self.n_e = n_e
#         self.e_dim = e_dim
#         self.beta = beta
#         self.decay = decay
#         self.eps = eps

#         # Codebook
#         self.embedding = nn.Embedding(self.n_e, self.e_dim)
#         self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

#         # EMA buffers
#         self.register_buffer('ema_cluster_size', torch.zeros(self.n_e))
#         self.register_buffer('ema_w', torch.zeros(self.n_e, self.e_dim))

#     def forward(self, z):
#         """
#         z: (B, C, H, W)
#         Returns:
#             loss, z_q, perplexity, min_encodings, min_encoding_indices
#         """

#         device = z.device

#         # (B, C, H, W) -> (B, H, W, C)
#         z = z.permute(0, 2, 3, 1).contiguous()
#         z_flattened = z.view(-1, self.e_dim)  # (B*H*W, C)

#         # Compute distances (z - e)^2 = z^2 + e^2 - 2 z e^T
#         d = (
#             torch.sum(z_flattened ** 2, dim=1, keepdim=True)
#             + torch.sum(self.embedding.weight ** 2, dim=1)
#             - 2 * torch.matmul(z_flattened, self.embedding.weight.t())
#         )

#         # Find closest encodings
#         min_encoding_indices = torch.argmin(d, dim=1).unsqueeze(1)  # (B*H*W, 1)
#         min_encodings = torch.zeros(
#             min_encoding_indices.shape[0], self.n_e, device=device
#         )
#         min_encodings.scatter_(1, min_encoding_indices, 1)  # one-hot

#         # Quantize
#         z_q = torch.matmul(min_encodings, self.embedding.weight)  # (B*H*W, C)
#         z_q = z_q.view(z.shape)  # (B, H, W, C)

#         # EMA updates for the codebook (only during training)
#         if self.training:
#             # Update cluster size
#             encodings_sum = min_encodings.sum(0)  # (n_e,)
#             self.ema_cluster_size.mul_(self.decay).add_(encodings_sum, alpha=1.0 - self.decay)

#             # Update ema_w (sum of assigned z)
#             dw = torch.matmul(min_encodings.t(), z_flattened)  # (n_e, C)
#             self.ema_w.mul_(self.decay).add_(dw, alpha=1.0 - self.decay)

#             # Normalization term to avoid "dead" codes
#             n = self.ema_cluster_size.sum()
#             cluster_size = (
#                 (self.ema_cluster_size + self.eps)
#                 / (n + self.n_e * self.eps) * n
#             )

#             # Normalize ema_w by cluster size to get new embeddings
#             normalized_embeds = self.ema_w / cluster_size.unsqueeze(1)
#             self.embedding.weight.data.copy_(normalized_embeds)

#         # Commitment loss (no codebook loss since we update with EMA)
#         loss = self.beta * torch.mean((z_q.detach() - z) ** 2)

#         # Straight-through estimator
#         z_q = z + (z_q - z).detach()

#         # Perplexity
#         e_mean = torch.mean(min_encodings, dim=0)
#         perplexity = torch.exp(-torch.sum(e_mean * torch.log(e_mean + 1e-10)))

#         # Back to (B, C, H, W)
#         z_q = z_q.permute(0, 3, 1, 2).contiguous()

#         return loss, z_q, perplexity, min_encodings, min_encoding_indices


class VQVAEQuat(nn.Module):
    def __init__(
        self,
        h_dim,
        res_h_dim,
        n_res_layers,
        n_embeddings_motion,      # NEW: separate codebook size for motion
        n_embeddings_rotation,    # NEW: separate codebook size for rotation
        embedding_dim_motion,     # NEW: can be different dims
        embedding_dim_rotation,   # NEW: typically smaller
        beta,
        save_img_embedding_map=False,
    ):
        super().__init__()
        
        # Encoder outputs to both pathways
        self.encoder = Encoder1D(6, h_dim, n_res_layers, res_h_dim)
        
        # Split into two pathways
        self.pre_quant_motion = nn.Conv1d(
            h_dim, embedding_dim_motion, kernel_size=1, stride=1
        )
        self.pre_quant_rotation = nn.Conv1d(
            h_dim, embedding_dim_rotation, kernel_size=1, stride=1
        )
        
        # Two separate vector quantizers
        self.vq_motion = VectorQuantizerEMA(
            n_embeddings_motion, embedding_dim_motion, beta
        )
        self.vq_rotation = VectorQuantizerEMA(
            n_embeddings_rotation, embedding_dim_rotation, beta
        )
        
        # Decoder takes concatenated codes
        self.decoder = Decoder1D(
            embedding_dim_motion,  # concatenated input
            h_dim, 
            n_res_layers, 
            res_h_dim
        )
        
        # Quaternion head only uses rotation codes
        self.quat_head = QuaternionHead(embedding_dim_rotation)
        
        if save_img_embedding_map:
            self.img_to_embedding_map = {
                'motion': {i: [] for i in range(n_embeddings_motion)},
                'rotation': {i: [] for i in range(n_embeddings_rotation)}
            }
        else:
            self.img_to_embedding_map = None
    
    def forward(self, x, verbose=False):
        # x: rotated signal, shape (B, 6, T)
        z_e = self.encoder(x)  # (B, h_dim, T_latent)
        
        # Split into two pathways
        z_e_motion = self.pre_quant_motion(z_e)      # (B, emb_dim_motion, T)
        z_e_rotation = self.pre_quant_rotation(z_e)  # (B, emb_dim_rot, T)
        
        # Quantize separately
        z_e_motion_2d = z_e_motion.unsqueeze(2)      # (B, C, 1, T)
        z_e_rotation_2d = z_e_rotation.unsqueeze(2)  # (B, C, 1, T)
        
        loss_motion, z_q_motion, perp_motion, _, _ = self.vq_motion(z_e_motion_2d)
        loss_rotation, z_q_rotation, perp_rotation, _, _ = self.vq_rotation(z_e_rotation_2d)
        
        # Combine losses
        embedding_loss = loss_motion + loss_rotation
        perplexity = (perp_motion + perp_rotation) / 2  # or return both separately
        
        # Back to 1D
        z_q_motion_1d = z_q_motion.squeeze(2)      # (B, emb_dim_motion, T)
        z_q_rotation_1d = z_q_rotation.squeeze(2)  # (B, emb_dim_rot, T)
        
        # Concatenate for decoder
        z_q_combined = torch.cat([z_q_motion_1d], dim=1)
        x_hat = self.decoder(z_q_combined)  # reconstructed canonical signal
        
        # Quaternion prediction from rotation codes only
        quat_raw = self.quat_head(z_q_rotation_1d)  # (B, 4)
        quat_pred = quat_raw / (quat_raw.norm(dim=-1, keepdim=True) + 1e-8)
        
        if verbose:
            print('input (rot)        :', x.shape)
            print('encoded            :', z_e.shape)
            print('motion codes       :', z_q_motion_1d.shape)
            print('rotation codes     :', z_q_rotation_1d.shape)
            print('combined codes     :', z_q_combined.shape)
            print('reconstructed      :', x_hat.shape)
            print('quat_pred          :', quat_pred.shape)
        
        return embedding_loss, x_hat.permute(0,2,1), perplexity, quat_pred, z_q_motion_1d, z_q_rotation_1d
    


class HARFromVQVAE(nn.Module):
    """
    Multi-task model that uses both motion and rotation branches:
    - Motion branch → Activity recognition (HAR)
    - Rotation branch → Quaternion prediction
    
    Both branches can be finetuned end-to-end.
    """

    def __init__(
        self, 
        vqvae: VQVAEQuat, 
        num_classes: int, 
        freeze_encoder: bool = False,
        freeze_motion_branch: bool = False,
        freeze_rotation_branch: bool = False
    ):
        super().__init__()
        
        # Shared encoder
        self.encoder = vqvae.encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
        
        # Motion branch (for HAR)
        self.pre_quant_motion = vqvae.pre_quant_motion
        self.vq_motion = vqvae.vq_motion
        if freeze_motion_branch:
            for p in self.pre_quant_motion.parameters():
                p.requires_grad = False
            for p in self.vq_motion.parameters():
                p.requires_grad = False
        
        # Rotation branch (for quaternion prediction)
        self.pre_quant_rotation = vqvae.pre_quant_rotation
        self.vq_rotation = vqvae.vq_rotation
        self.quat_head = vqvae.quat_head
        if freeze_rotation_branch:
            for p in self.pre_quant_rotation.parameters():
                p.requires_grad = False
            for p in self.vq_rotation.parameters():
                p.requires_grad = False
            for p in self.quat_head.parameters():
                p.requires_grad = False
        
        # # HAR classifier head (uses motion features)
        # self.har_classifier = nn.Sequential(
        #     nn.AdaptiveAvgPool1d(1),           # (B, embedding_dim_motion, T) -> (B, embedding_dim_motion, 1)
        #     nn.Flatten(start_dim=1),           # (B, embedding_dim_motion)
        #     nn.Linear(vqvae.vq_motion.e_dim, 256),
        #     nn.BatchNorm1d(256),
        #     nn.ReLU(),
        #     nn.Dropout(0.3),
        #     nn.Linear(256, num_classes)
        # )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(start_dim=1),
            nn.Linear(64, num_classes)  # Just 128 -> num_classes
        )
    def forward(self, x, return_quaternion=True):
        """
        Args:
            x: (B, 6, T) - input sensor data
            return_quaternion: whether to return quaternion predictions
            
        Returns:
            If return_quaternion=True:
                logits: (B, num_classes) - activity classification
                quat_pred: (B, 4) - normalized quaternion prediction
            Else:
                logits: (B, num_classes)
        """
        # Shared encoder
        z_e = self.encoder(x)  # (B, h_dim, T_latent)
        
        # Motion branch for HAR
        z_e_motion = self.pre_quant_motion(z_e)
        
        # HAR classification
        logits = self.classifier(z_e)  # (B, num_classes)
        
        if return_quaternion:
            # Rotation branch for quaternion prediction
            z_e_rotation = self.pre_quant_rotation(z_e)  # (B, embedding_dim_rotation, T)
            z_e_rotation_2d = z_e_rotation.unsqueeze(2)  # (B, C, 1, T)
            _, z_q_rotation, _, _, _ = self.vq_rotation(z_e_rotation_2d)
            z_q_rotation_1d = z_q_rotation.squeeze(2)    # (B, embedding_dim_rotation, T)
            
            # Quaternion prediction
            quat_raw = self.quat_head(z_q_rotation_1d)   # (B, 4)
            quat_pred = quat_raw / (quat_raw.norm(dim=-1, keepdim=True) + 1e-8)
            
            return logits, quat_pred, z_e
        else:
            return logits, z_e




import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse your existing building blocks:
# Encoder1D, Decoder1D, VectorQuantizer or VectorQuantizerEMA, QuaternionHead
# from VQVAE.py
# :contentReference[oaicite:3]{index=3}

def random_time_mask(x, mask_ratio=0.5, block_size=8):
    """
    x: (B, C, T)
    Returns:
        x_masked: (B, C, T)
        mask: (B, 1, T) True where masked
    """
    if mask_ratio <= 0:
        mask = torch.zeros(x.size(0), 1, x.size(-1), device=x.device, dtype=torch.bool)
        return x, mask

    B, C, T = x.shape
    mask = torch.zeros(B, T, device=x.device, dtype=torch.bool)

    num_mask = int(T * mask_ratio)
    for b in range(B):
        masked = 0
        while masked < num_mask:
            start = torch.randint(0, max(1, T - block_size + 1), (1,), device=x.device).item()
            end = min(T, start + block_size)
            newly = (~mask[b, start:end]).sum().item()
            mask[b, start:end] = True
            masked += newly

    mask = mask.unsqueeze(1)  # (B, 1, T)
    x_masked = x.clone()
    x_masked[mask.expand_as(x)] = 0.0  # simple zero-mask
    return x_masked, mask




import torch
import torch.nn as nn
import torch.nn.functional as F


class VQVAEEncoderForMaskCAE(nn.Module):
    """
    Wraps your Encoder1D + pre-quant conv so it can take MaskCAE-style input.
    Input:  (B, 1, T, S)
    Output: (B, embedding_dim, T_latent)
    """
    def __init__(self, in_dim, h_dim, n_res_layers, res_h_dim, embedding_dim):
        super().__init__()
        self.encoder = Encoder1D(in_dim, h_dim, n_res_layers, res_h_dim)
        self.pre_quant = nn.Conv1d(h_dim, embedding_dim, kernel_size=1, stride=1)

        # Your Encoder1D downsamples T by 4 with the current conv stack:
        # 128 -> 64 -> 32 -> 32
        self.downsample_ratio = 4
        self.embedding_dim = embedding_dim

    def forward(self, x_bchw):
        # (B, 1, T, S) -> (B, S, T)
        x_1d = x_bchw.squeeze(1).permute(0, 2, 1).contiguous()
        z = self.encoder(x_1d)          # (B, h_dim, T_latent)
        z = self.pre_quant(z)          # (B, embedding_dim, T_latent)
        return z


class VQVAEDecoderForMaskCAE(nn.Module):
    """
    Wraps your Decoder1D so it returns MaskCAE-style shape.
    Input:  (B, embedding_dim, T_latent)
    Output: (B, 1, T, S)
    """
    def __init__(self, embedding_dim, h_dim, n_res_layers, res_h_dim, out_dim):
        super().__init__()
        # Your Decoder1D in the file is hard-coded to output 6 channels.
        # If you want generality, you can edit Decoder1D to accept out_dim.
        self.decoder = Decoder1D(embedding_dim, h_dim, n_res_layers, res_h_dim,out_dim)
        self.out_dim = out_dim
        
        # Add an additional upsampling layer to get from 64 to 128 timesteps
        self.upsample = nn.ConvTranspose1d(out_dim, out_dim, kernel_size=4, stride=2, padding=1)

    def forward(self, z_1d):
        x_hat = self.decoder(z_1d)  # (B, out_dim(=6), T=64)
        x_hat = self.upsample(x_hat)  # (B, 6, T=128)
        # (B, S, T) -> (B, 1, T, S)
        rec_bchw = x_hat.permute(0, 2, 1).unsqueeze(1).contiguous()
        return rec_bchw


class MaskCAE_VQVAE(nn.Module):
    """
    MaskCAE-style masking + loss, using VQVAE encoder/decoder.
    This intentionally removes:
      - SparseEncoder conversion
      - multi-scale hierarchy
      - densify + mask tokens
      - LightDecoder

    It keeps:
      - 2D patch masking over (time patches x sensors)
      - masked-only reconstruction loss
    """
    def __init__(
        self,
        encoder_1d: VQVAEEncoderForMaskCAE,
        decoder_1d: VQVAEDecoderForMaskCAE,
        input_size=(128, 6),
        mask_ratio=0.6,
        sup_window_length=True,
    ):
        super().__init__()
        self.encoder_1d = encoder_1d
        self.decoder_1d = decoder_1d

        self.input_size = input_size
        self.mask_ratio = mask_ratio
        self.sup_window_length = sup_window_length

        self.downsample_raito = encoder_1d.downsample_ratio
        self.Tmap_size = input_size[0] // self.downsample_raito
        self.Smap_size = input_size[1]

        self.len_keep = round(self.Tmap_size * self.Smap_size * (1 - mask_ratio))

    def mask(self, B: int, device, generator=None):
        f = self.Tmap_size
        s = self.Smap_size
        idx = torch.rand(B, f * s, generator=generator).argsort(dim=1)
        idx = idx[:, :self.len_keep].to(device)
        return torch.zeros(B, f * s, dtype=torch.bool, device=device)\
            .scatter_(dim=1, index=idx, value=True)\
            .view(B, 1, f, s)

    def patchify(self, bchw):
        # Same structure as MaskCAE, but uses our downsample ratio.
        p = self.downsample_raito
        h = self.Tmap_size
        w = self.Smap_size
        B, C = bchw.shape[:2]
        bchw = bchw.reshape((B, C, h, p, w, 1))
        bchw = torch.einsum('bchpwq->bhwpqc', bchw)
        bln = bchw.reshape((B, h * w, C * p))
        return bln

    def unpatchify(self, bln):
        p = self.downsample_raito
        h = self.Tmap_size
        w = self.Smap_size
        B = bln.shape[0]
        C = bln.shape[-1] // p
        bln = bln.reshape((B, h, w, p, 1, C))
        bln = torch.einsum('bhwpqc->bchpwq', bln)
        bchw = bln.reshape((B, C, h * p, w))
        return bchw

    def forward(self, inp_bchw: torch.Tensor, active_b1fs=None, vis=False):
        # Optional padding behavior copied from MaskCAE
        if not self.sup_window_length:
            inp_bchw = F.pad(inp_bchw, pad=(0, 0, 1, 1), mode='replicate')

        # 1) Mask grid at feature-map resolution
        if active_b1fs is None:
            active_b1fs = self.mask(inp_bchw.shape[0], inp_bchw.device)

        # 2) Expand mask to input resolution along time
        active_b1hw = active_b1fs.repeat_interleave(self.downsample_raito, 2)
        masked_bchw = inp_bchw * active_b1hw

        # 3) Encode + decode with your blocks
        z = self.encoder_1d(masked_bchw)   # (B, emb_dim, T_latent)
        rec_bchw = self.decoder_1d(z)      # (B, 1, T, S)

        # 4) Masked-only reconstruction loss (same idea as MaskCAE)
        inp, rec = self.patchify(inp_bchw), self.patchify(rec_bchw)

        mean = inp.mean(dim=-1, keepdim=True)
        var = (inp.var(dim=-1, keepdim=True) + 1e-6) ** 0.5
        inp_norm = (inp - mean) / var

        l2_loss = ((rec - inp_norm) ** 2).mean(dim=2)

        non_active = active_b1fs.logical_not().int().view(active_b1fs.shape[0], -1)
        recon_loss = l2_loss.mul_(non_active).sum() / (non_active.sum() + 1e-8)

        if vis:
            # similar to MaskCAE visualization behavior
            rec_denorm = self.unpatchify(rec * var + mean)
            rec_or_inp = torch.where(active_b1hw, inp_bchw, rec_denorm)
            return [inp_bchw, masked_bchw, rec_or_inp, active_b1hw]

        return recon_loss


import torch
import torch.nn as nn


import torch
import torch.nn as nn

class HARMaskCAE_LinearProbe(nn.Module):
    def __init__(
        self,
        maskcae_model,
        num_classes: int,
        freeze_backbone: bool = True,
        feature_dim: int = None,
    ):
        super().__init__()

        # Your backbone
        self.backbone = maskcae_model.encoder_1d_siamese_1.encoder

        # Try to infer feature dim if not provided
        if feature_dim is None:
            feature_dim = getattr(self.backbone, "embedding_dim", None)

        # Fallback if the attribute doesn't exist
        if feature_dim is None:
            # You can set this manually if needed
            feature_dim = 64

        self.feature_dim = feature_dim

        # 1D global pooling
        self.pool = nn.AdaptiveAvgPool1d(1)

        # Pure linear probe head
        self.classifier = nn.Linear(self.feature_dim, num_classes)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, x):
        """
        x: (B, 1, T, S) e.g. (B, 1, 128, 6)
        encoder_1d should internally handle shape conversion if it's your wrapper.
        """
        x_1d = x.squeeze(1).permute(0, 2, 1).contiguous()
        feat = self.backbone(x_1d)  # expected: (B, C, L)

        # Global average over temporal latent length
        pooled = self.pool(feat).squeeze(-1)  # (B, C)

        logits = self.classifier(pooled)      # (B, num_classes)
        return logits

class HARMaskCAEClass(nn.Module):
    def __init__(
        self,
        maskcae_model,
        num_classes: int,
        freeze_backbone: bool = True,
        feature_dim: int = None,
        classifier_type: str = "Linear"
    ):
        super().__init__()

        # Your backbone
        self.backbone = maskcae_model.encoder_1d_siamese_1.encoder
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.classifier_type = classifier_type
        self.classifier = self.get_classifier()
        
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        else:
            for p in self.backbone.parameters():
                p.requires_grad = True


    def get_classifier(self):
        if self.classifier_type == 'MLP':
            return nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(start_dim=1),
                nn.Linear(self.feature_dim, self.feature_dim*2),
                nn.ReLU(),
                nn.Linear(self.feature_dim*2, self.num_classes))
        elif self.classifier_type == 'Linear':
            return nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(start_dim=1),
                nn.Linear(self.feature_dim, self.num_classes)
            )
        else:
            raise ValueError(f"The classifier type should be either MLP or Linear but {self.classifier_type} was given")


    def forward(self, x):
        """
        x: (B, 1, T, S) e.g. (B, 1, 128, 6)
        encoder_1d should internally handle shape conversion if it's your wrapper.
        """
        x_1d = x.squeeze(1).permute(0, 2, 1).contiguous()
        feat = self.backbone(x_1d)  # expected: (B, C, L)
        logits = self.classifier(feat)      # (B, num_classes)
        return logits

class HARMaskCAE_Classifier(nn.Module):
    def __init__(
        self,
        maskcae_model,
        num_classes: int,
        feature_dim: int = None,
        freeze_backbone: bool = True,
        classifier_type: str = 'Linear'  # 'Linear' or 'MLP'
        
    ):
        super().__init__()

        # Your backbone
        self.backbone = maskcae_model.encoder_1d_siamese_1.encoder
        self.feature_dim, self.classifier_type, self.num_classes = feature_dim, classifier_type, num_classes
        self.classifier = self.get_classifier()
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False


    def get_classifier(self):
        if self.classifier_type == 'MLP':
            return nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(start_dim=1),
                nn.Linear(self.feature_dim, self.feature_dim*2),
                nn.ReLU(),
                nn.Linear(self.feature_dim*2, self.num_classes))
        elif self.classifier_type == 'Linear':
            return nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(start_dim=1),
                nn.Linear(self.feature_dim, self.num_classes)
            )
        else:
            raise ValueError(f"The classifier type should be either MLP or Linear but {self.classifier_type} was given")




    def forward(self, x):
        """
        x: (B, 1, T, S) e.g. (B, 1, 128, 6)
        encoder_1d should internally handle shape conversion if it's your wrapper.
        """
        x_1d = x.squeeze(1).permute(0, 2, 1).contiguous()
        feat = self.backbone(x_1d)  # expected: (B, C, L)
        logits = self.classifier(feat)      # (B, num_classes)
        return logits


import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskCAE_Quat(nn.Module):
    """
    MaskCAE-style masking + loss, using VQVAE encoder/decoder.
    Extended with:
      - Two latent spaces:
          * z_rec for reconstruction
          * z_rot for quaternion prediction
      - Optional disentanglement loss

    Keeps:
      - 2D patch masking over (time patches x sensors)
      - masked-only reconstruction loss
    """
    def __init__(
        self,
        encoder_1d,
        decoder_1d,
        quaternion_head: nn.Module = None,
        input_size=(128, 6),
        mask_ratio=0.6,
        sup_window_length=True,

        # latent sizes for the two branches
        emb_dim_rec=None,
        emb_dim_rot=None,

        # loss weights
        w_recon=1.0,
        w_quat=1.0,
        w_dis=0.01,
        w_temp=0.0,
    ):
        super().__init__()
        self.encoder_1d = encoder_1d
        self.decoder_1d = decoder_1d
        self.quat_helper = QuaternionHelpers()
        

        self.input_size = input_size
        self.mask_ratio = mask_ratio
        self.sup_window_length = sup_window_length

        # NOTE: keep your original attribute name if other code depends on it
        self.downsample_raito = encoder_1d.downsample_ratio
        self.Tmap_size = input_size[0] // self.downsample_raito
        self.Smap_size = input_size[1]

        self.len_keep = round(self.Tmap_size * self.Smap_size * (1 - mask_ratio))

        # Infer encoder embedding dim if possible
        # You may need to replace this with your actual attribute name.
        enc_dim = getattr(encoder_1d, "embedding_dim", None) \
                  or getattr(encoder_1d, "emb_dim", None) \
                  or getattr(encoder_1d, "out_dim", None)

        if enc_dim is None:
            # Fallback: require user to pass sizes explicitly
            # (Still no clarifying question; just a safe default behavior)
            enc_dim = 256

        self.enc_dim = enc_dim

        # Decide branch dims
        self.emb_dim_rec = emb_dim_rec or enc_dim
        self.emb_dim_rot = emb_dim_rot or enc_dim
        self.quaternion_head = QuaternionHead(embedding_dim_rotation=self.emb_dim_rot) if quaternion_head is None else quaternion_head

        # Two projection heads to form two latent spaces
        self.proj_rec = nn.Conv1d(enc_dim, self.emb_dim_rec, kernel_size=1)
        self.proj_rot = nn.Conv1d(enc_dim, self.emb_dim_rot, kernel_size=1)

        # If quaternion head exists, it should consume emb_dim_rot
        # Your QuaternionHead signature: QuaternionHead(embedding_dim_rotation)
        # so ensure you instantiate it with emb_dim_rot externally
        # or do it here if you prefer.
        self.w_recon = w_recon
        self.w_quat = w_quat
        self.w_dis = w_dis
        self.w_temp = w_temp

    def mask(self, B: int, device, generator=None):
        f = self.Tmap_size
        s = self.Smap_size
        idx = torch.rand(B, f * s, generator=generator).argsort(dim=1)
        idx = idx[:, :self.len_keep].to(device)
        return torch.zeros(B, f * s, dtype=torch.bool, device=device) \
            .scatter_(dim=1, index=idx, value=True) \
            .view(B, 1, f, s)

    def patchify(self, bchw):
        p = self.downsample_raito
        h = self.Tmap_size
        w = self.Smap_size
        B, C = bchw.shape[:2]
        bchw = bchw.reshape((B, C, h, p, w, 1))
        bchw = torch.einsum('bchpwq->bhwpqc', bchw)
        bln = bchw.reshape((B, h * w, C * p))
        return bln

    def unpatchify(self, bln):
        p = self.downsample_raito
        h = self.Tmap_size
        w = self.Smap_size
        B = bln.shape[0]
        C = bln.shape[-1] // p
        bln = bln.reshape((B, h, w, p, 1, C))
        bln = torch.einsum('bhwpqc->bchpwq', bln)
        bchw = bln.reshape((B, C, h * p, w))
        return bchw

    # @staticmethod
    # def quaternion_loss(q_pred, q_gt, eps=1e-8):
    #     """
    #     Sign-invariant quaternion loss.
    #     Both q and -q represent the same rotation.

    #     q_pred, q_gt: (B, 4)
    #     """
        
    #     q_pred = F.normalize(q_pred, dim=-1, eps=eps)
    #     q_gt = F.normalize(q_gt, dim=-1, eps=eps)
    #     dot = (q_pred * q_gt).sum(dim=-1).abs()  # (B,)
    #     # 1 - dot^2 is smooth and common
    #     return (1.0 - dot.pow(2)).mean()
    
    @staticmethod
    def quaternion_loss(q_pred, q_gt, eps=1e-8):
        q_pred = F.normalize(q_pred, dim=-1, eps=eps)
        q_gt   = F.normalize(q_gt,   dim=-1, eps=eps)

        dot = (q_pred * q_gt).sum(dim=-1)           # (B,)
        dot = dot.clamp(-1.0 + eps, 1.0 - eps)
        dot = dot.abs()                             # sign-invariant

        # loss ≈ 2 * sin^2(theta/4); better gradients for large errors
        loss = 1.0 - dot
        return F.mse_loss(q_pred, q_gt.squeeze()).mean()
        
    
    # @staticmethod
    # def quaternion_loss(q_pred, q_gt, eps=1e-8):
    #     q_pred = F.normalize(q_pred, dim=-1, eps=eps)
    #     q_gt   = F.normalize(q_gt, dim=-1, eps=eps)

    #     dot = (q_pred * q_gt).sum(dim=-1, keepdim=True)
    #     q_gt = torch.where(dot < 0, -q_gt, q_gt)  # avoid abs

    #     dot = (q_pred * q_gt).sum(dim=-1).clamp(0.0, 1.0)
    #     err = 1.0 - dot
    #     return F.huber_loss(err, torch.zeros_like(err), delta=0.1)

    # @staticmethod
    # def quaternion_loss(q_pred, q_gt, eps=1e-8):
    #     q_pred = F.normalize(q_pred, dim=-1, eps=eps)
    #     q_gt   = F.normalize(q_gt, dim=-1, eps=eps)

    #     dot = (q_pred * q_gt).sum(dim=-1, keepdim=True)
    #     q_gt = torch.where(dot < 0, -q_gt, q_gt)

    #     dot = (q_pred * q_gt).sum(dim=-1).clamp(-1.0 + 1e-7, 1.0 - 1e-7)

    #     angle = 2 * torch.acos(dot.abs().clamp(-1 + 1e-7, 1 - 1e-7))
    #     loss = angle.mean()
    #     # smooth L1 on angle
    #     return loss

    @staticmethod
    def disentanglement_xcov(z_rec, z_rot, eps=1e-6):
        """
        Cross-covariance penalty between two representations.
        z_rec: (B, D1)
        z_rot: (B, D2)
        """
        B = z_rec.shape[0]
        if B < 2:
            return z_rec.new_tensor(0.0)

        # Normalize per-dimension
        z1 = z_rec - z_rec.mean(dim=0, keepdim=True)
        z2 = z_rot - z_rot.mean(dim=0, keepdim=True)

        z1 = z1 / (z1.std(dim=0, keepdim=True) + eps)
        z2 = z2 / (z2.std(dim=0, keepdim=True) + eps)

        # Cross-cov
        xcov = (z1.T @ z2) / (B - 1)  # (D1, D2)
        return (xcov ** 2).mean()

    def temporal_smoothness(self, z):
        return (z[..., 1:] - z[..., :-1]).pow(2).mean()

    def forward(
        self,
        inp_bchw: torch.Tensor,
        original_bchw: torch.Tensor,
        corrected_bchw: torch.Tensor = None,
        quat_target: torch.Tensor = None,
        active_b1fs=None,
        vis=False,
        return_dict=True,
    ):
        """
        Args:
            inp_bchw: (B, 1, T, S)
            quat_target: (B, 4), optional
            active_b1fs: optional precomputed mask at feature map resolution
            vis: MaskCAE-like visualization
            return_dict: if False and no quat_target, return recon_loss for backward compat

        Returns:
            - If vis: list of visualization tensors
            - Else:
                * dict with losses and optional quat_pred
                * or recon_loss only (backward compat)
        """
        # Optional padding behavior copied from MaskCAE
        if not self.sup_window_length:
            inp_bchw = F.pad(inp_bchw, pad=(0, 0, 1, 1), mode='replicate')
            original_bchw = F.pad(original_bchw, pad=(0, 0, 1, 1), mode='replicate')
            if corrected_bchw is not None:
                corrected_bchw = F.pad(corrected_bchw, pad=(0, 0, 1, 1), mode='replicate')

        # 1) Mask grid at feature-map resolution
        if active_b1fs is None:
            active_b1fs = self.mask(inp_bchw.shape[0], inp_bchw.device)

        # 2) Expand mask to input resolution along time
        active_b1hw = active_b1fs.repeat_interleave(self.downsample_raito, 2)
        masked_bchw = inp_bchw * active_b1hw
        

        # 3) Shared encode
        h = self.encoder_1d(masked_bchw)  # (B, enc_dim, T_latent)
        h_quat_input = self.encoder_1d(inp_bchw)  # (B, enc_dim, T_latent)
        h_quat_original = self.encoder_1d(original_bchw)  # (B, enc_dim, T_latent)

        # 4) Two latent spaces via projections
        z_rec = self.proj_rec(h)  # (B, emb_dim_rec, T_latent)
        z_rot_input = self.proj_rot(h_quat_input)  # (B, emb_dim_rot, T_latent)

        # 5) Reconstruction branch
        rec_bchw = self.decoder_1d(z_rec)  # (B, 1, T, S)

        # 6) Masked-only reconstruction loss
        inp, rec = self.patchify(original_bchw), self.patchify(rec_bchw)

        mean = inp.mean(dim=-1, keepdim=True)
        var = (inp.var(dim=-1, keepdim=True) + 1e-6) ** 0.5
        inp_norm = (inp - mean) / var

        l2_loss = ((rec - inp) ** 2).mean(dim=2)

        

        non_active = active_b1fs.logical_not().int().view(active_b1fs.shape[0], -1)
        recon_loss = (l2_loss.mul_(non_active).sum() / (non_active.sum() + 1e-8))*0.5

        if vis:
            rec_denorm = self.unpatchify(rec * var + mean)
            rec_or_inp = torch.where(active_b1hw, inp_bchw, rec_denorm)
            return [inp_bchw, masked_bchw, rec_or_inp, active_b1hw]

        # 7) Quaternion branch (optional)
        quat_pred = None
        quat_loss = None

        if self.quaternion_head is not None:
            quat_pred = self.quaternion_head(z_rot_input)  # (B, 4)
            # print(F.normalize(quat_pred, dim=-1, eps=1e-8))

            if quat_target is not None:
                quat_loss = self.quaternion_loss(quat_pred, quat_target)
                r_quaternion_target = self.quat_helper.quaternion_to_rotation_matrix(quat_pred)
                
                # Ensure rotation matrix is always (B, 3, 3) - remove any extra dimensions
                while r_quaternion_target.dim() > 3:
                    r_quaternion_target = r_quaternion_target.squeeze(1)
                
                input_signal = original_bchw.squeeze(1)  # (B, T, S)
                
                corrected_signal = self.quat_helper.apply_rotation_to_signal_1(
                    input_signal,
                    r_quaternion_target
                )  # (B, T, S)
                
                # Ensure shapes match for MSE loss: add channel dimension back
                corrected_signal = corrected_signal.unsqueeze(1)  # (B, 1, T, S)
                z_corrected = self.proj_rot(self.encoder_1d(corrected_signal))
                z_original = self.proj_rot(self.encoder_1d(corrected_bchw))

                

                quat_loss += (1 - F.cosine_similarity(z_corrected, z_original, dim=-1).mean())


            else:
                # no supervision provided
                quat_loss = inp_bchw.new_tensor(0.0)


        # 9) Total
        total = self.w_recon * recon_loss
        if quat_loss is not None:
            total = total + self.w_quat * quat_loss
        total = total 

        # Backward compatible path:
        if (self.quaternion_head is None) and (quat_target is None) and (not return_dict):
            return recon_loss

        return {
            "loss": total,
            "recon_loss": recon_loss * self.w_recon,
            "quat_loss": quat_loss * self.w_quat if quat_loss is not None else None,
            "quat_pred": quat_pred,
            "z_rec": z_rec,
            "z_rot_input": z_rot_input,
        }



import torch
import torch.nn as nn
import torch.nn.functional as F

class SiamMaskCAE(nn.Module):
    """
    MaskCAE-style masking + loss, using VQVAE encoder/decoder.
    Extended with:
      - Two latent spaces:
          * z_rec for reconstruction
          * z_rot for quaternion prediction
      - Optional disentanglement loss

    Keeps:
      - 2D patch masking over (time patches x sensors)
      - masked-only reconstruction loss
    """
    def __init__(
        self,
        encoder_1d_siamese_1,
        decoder_1d,
        input_size=(128, 6),
        mask_ratio=0.6,
        sup_window_length=True,

        # latent sizes for the two branches
        emb_dim_rec=None,
        emb_dim_rot=None,

        # loss weights
        w_recon=1.0,
        w_siamese = 1.0
    ):
        super().__init__()
        self.encoder_1d_siamese_1 = encoder_1d_siamese_1
        self.decoder_1d = decoder_1d
        self.quat_helper = QuaternionHelpers()
        

        self.input_size = input_size
        self.mask_ratio = mask_ratio
        self.sup_window_length = sup_window_length

        # NOTE: keep your original attribute name if other code depends on it
        self.downsample_raito = encoder_1d_siamese_1.downsample_ratio
        self.Tmap_size = input_size[0] // self.downsample_raito
        self.Smap_size = input_size[1]

        self.len_keep = round(self.Tmap_size * self.Smap_size * (1 - mask_ratio))

        # Infer encoder embedding dim if possible
        # You may need to replace this with your actual attribute name.
        enc_dim = getattr(encoder_1d_siamese_1, "embedding_dim", None) \
                  or getattr(encoder_1d_siamese_1, "emb_dim", None) \
                  or getattr(encoder_1d_siamese_1, "out_dim", None)

        if enc_dim is None:
            # Fallback: require user to pass sizes explicitly
            # (Still no clarifying question; just a safe default behavior)
            enc_dim = 256

        self.enc_dim = enc_dim

        # Decide branch dims
        self.emb_dim_rec = emb_dim_rec or enc_dim
        self.emb_dim_rot = emb_dim_rot or enc_dim
        # self.quaternion_head = QuaternionHead(embedding_dim_rotation=self.emb_dim_rot) if quaternion_head is None else quaternion_head

        # Two projection heads to form two latent spaces
        self.proj_rec_1 = nn.Sequential(
            nn.Conv1d(enc_dim, self.emb_dim_rec, kernel_size=1)
        )
        
        # Projection layer to reduce concatenated features to decoder input size
        self.concat_proj = nn.Conv1d(self.emb_dim_rec * 2, self.emb_dim_rec, kernel_size=1)

        self.projector = nn.Sequential(
            nn.Conv1d(64, 128, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, 1, bias=True),
        )

        self.predictor = nn.Sequential(
            nn.Conv1d(128, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 128, 1, bias=True),
        )
        # If quaternion head exists, it should consume emb_dim_rot
        # Your QuaternionHead signature: QuaternionHead(embedding_dim_rotation)
        # so ensure you instantiate it with emb_dim_rot externally
        # or do it here if you prefer.
        self.w_recon = w_recon
        self.w_siamese = w_siamese

    def mask(self, B: int, mask_ratio: float, device, generator=None):
        self.len_keep = round(self.Tmap_size * self.Smap_size * (1 - mask_ratio))
        f = self.Tmap_size
        s = self.Smap_size
        idx = torch.rand(B, f * s, generator=generator).argsort(dim=1)
        idx = idx[:, :self.len_keep].to(device)
        return torch.zeros(B, f * s, dtype=torch.bool, device=device) \
            .scatter_(dim=1, index=idx, value=True) \
            .view(B, 1, f, s)

    def patchify(self, bchw):
        p = self.downsample_raito
        h = self.Tmap_size
        w = self.Smap_size
        B, C = bchw.shape[:2]
        bchw = bchw.reshape((B, C, h, p, w, 1))
        bchw = torch.einsum('bchpwq->bhwpqc', bchw)
        bln = bchw.reshape((B, h * w, C * p))
        return bln

    def unpatchify(self, bln):
        p = self.downsample_raito
        h = self.Tmap_size
        w = self.Smap_size
        B = bln.shape[0]
        C = bln.shape[-1] // p
        bln = bln.reshape((B, h, w, p, 1, C))
        bln = torch.einsum('bhwpqc->bchpwq', bln)
        bchw = bln.reshape((B, C, h * p, w))
        return bchw


    def recons_loss(self,original_bchw,rec_bchw_1, active_b1fs):
        inp, rec = self.patchify(original_bchw), self.patchify(rec_bchw_1)

        mean = inp.mean(dim=-1, keepdim=True)
        var = (inp.var(dim=-1, keepdim=True) + 1e-6) ** 0.5
        inp_norm = (inp - mean) / var

        l2_loss = ((rec - inp) ** 2).mean(dim=2)

        

        non_active = active_b1fs.logical_not().int().view(active_b1fs.shape[0], -1)
        return l2_loss.mul_(non_active).sum() / (non_active.sum() + 1e-8)


    def D(self, p, z):
        z = z.detach()
        p = F.normalize(p, dim=1)   # normalize over channels C
        z = F.normalize(z, dim=1)
        return 1 - (p * z).sum(dim=1).mean()  # sum over C, mean over B and T

    def forward(
        self,
        inp_bchw: torch.Tensor,
        original_bchw: torch.Tensor,
        corrected_bchw: torch.Tensor = None,
        quat_target: torch.Tensor = None,
        active_b1fs=None,
        vis=False,
        return_dict=True,
    ):
        """
        Args:
            inp_bchw: (B, 1, T, S)
            quat_target: (B, 4), optional
            active_b1fs: optional precomputed mask at feature map resolution
            vis: MaskCAE-like visualization
            return_dict: if False and no quat_target, return recon_loss for backward compat

        Returns:
            - If vis: list of visualization tensors
            - Else:
                * dict with losses and optional quat_pred
                * or recon_loss only (backward compat)
        """
        # Optional padding behavior copied from MaskCAE
        if not self.sup_window_length:
            inp_bchw = F.pad(inp_bchw, pad=(0, 0, 1, 1), mode='replicate')
            original_bchw = F.pad(original_bchw, pad=(0, 0, 1, 1), mode='replicate')
            if corrected_bchw is not None:
                corrected_bchw = F.pad(corrected_bchw, pad=(0, 0, 1, 1), mode='replicate')

        # 1) Mask grid at feature-map resolution
        if active_b1fs is None:
            active_b1fs = self.mask(inp_bchw.shape[0], 0.3, inp_bchw.device)
            active_b2fs = self.mask(original_bchw.shape[0], 0.3, inp_bchw.device)

        # 2) Expand mask to input resolution along time
        active_b1hw     = active_b1fs.repeat_interleave(self.downsample_raito, 2)
        active_b2hw     = active_b2fs.repeat_interleave(self.downsample_raito, 2)
        masked_bchw     = inp_bchw * active_b1hw
        masked_original = original_bchw * active_b2hw
        

        # 3) Shared encode
        h_1 = self.encoder_1d_siamese_1(masked_bchw)  # (B, enc_dim, T_latent)
        h_2 = self.encoder_1d_siamese_1(masked_original)  # (B, enc_dim, T_latent)



        # 4) Two latent spaces via projections
        z_rec_1 = self.proj_rec_1(h_1)  # (B, emb_dim_rec, T_latent)
        z_rec_2 = self.proj_rec_1(h_2)  # (B, emb_dim_rec, T_latent)


        # 5) Reconstruction branch
        rec_bchw_1 = self.decoder_1d(z_rec_1)  # (B, 1, T, S)
        rec_bchw_2 = self.decoder_1d(z_rec_2)  # (B, 1, T, S)

        


        #Siamese Loss
        z1 = self.projector(z_rec_1)
        z2 = self.projector(z_rec_2)
        p1 = self.predictor(z1)
        p2 = self.predictor(z2)
        z1v, z2v = z1.mean(dim=2), z2.mean(dim=2)
        p1v, p2v = p1.mean(dim=2), p2.mean(dim=2)

        siamese_loss =self.D(p2v, z1v)
        # 6) Masked-only reconstruction loss
        recon_loss = self.recons_loss(inp_bchw, rec_bchw_1, active_b1fs)*0.5 + self.recons_loss(original_bchw, rec_bchw_2, active_b2fs)*0.5

        # 9) Total



        total = recon_loss + siamese_loss * self.w_siamese

        return {
            "loss": total,
            "recon_loss": recon_loss * self.w_recon,
            "siamese_loss": siamese_loss * self.w_siamese
        }


import torch
import torch.nn as nn
import torch.nn.functional as F

class SiamMaskCAE_views(nn.Module):
    """
    MaskCAE-style masking + loss, using VQVAE encoder/decoder.
    Extended with:
      - Two latent spaces:
          * z_rec for reconstruction
          * z_rot for quaternion prediction
      - Optional disentanglement loss

    Keeps:
      - 2D patch masking over (time patches x sensors)
      - masked-only reconstruction loss
    """
    def __init__(
        self,
        encoder_1d_siamese_1,
        decoder_1d,
        input_size=(128, 6),
        mask_ratio=0.6,
        sup_window_length=True,

        # latent sizes for the two branches
        emb_dim_rec=None,
        emb_dim_rot=None,

        # loss weights
        w_recon=1.0,
        w_siamese = 1.0
    ):
        super().__init__()
        self.encoder_1d_siamese_1 = encoder_1d_siamese_1
        self.decoder_1d = decoder_1d
        self.quat_helper = QuaternionHelpers()
        

        self.input_size = input_size
        self.mask_ratio = mask_ratio
        self.sup_window_length = sup_window_length

        # NOTE: keep your original attribute name if other code depends on it
        self.downsample_raito = encoder_1d_siamese_1.downsample_ratio
        self.Tmap_size = input_size[0] // self.downsample_raito
        self.Smap_size = input_size[1]

        self.len_keep = round(self.Tmap_size * self.Smap_size * (1 - mask_ratio))

        # Infer encoder embedding dim if possible
        # You may need to replace this with your actual attribute name.
        enc_dim = getattr(encoder_1d_siamese_1, "embedding_dim", None) \
                  or getattr(encoder_1d_siamese_1, "emb_dim", None) \
                  or getattr(encoder_1d_siamese_1, "out_dim", None)

        if enc_dim is None:
            # Fallback: require user to pass sizes explicitly
            # (Still no clarifying question; just a safe default behavior)
            enc_dim = 256

        self.enc_dim = enc_dim

        # Decide branch dims
        self.emb_dim_rec = emb_dim_rec or enc_dim
        self.emb_dim_rot = emb_dim_rot or enc_dim
        # self.quaternion_head = QuaternionHead(embedding_dim_rotation=self.emb_dim_rot) if quaternion_head is None else quaternion_head

        # Two projection heads to form two latent spaces
        self.proj_rec_1 = nn.Sequential(
            nn.Conv1d(enc_dim, self.emb_dim_rec, kernel_size=1)
        )
        
        # Projection layer to reduce concatenated features to decoder input size
        self.concat_proj = nn.Conv1d(self.emb_dim_rec * 2, self.emb_dim_rec, kernel_size=1)

        self.projector = nn.Sequential(
            nn.Conv1d(64, 128, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, 1, bias=True),
        )

        self.predictor = nn.Sequential(
            nn.Conv1d(128, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 128, 1, bias=True),
        )
        # If quaternion head exists, it should consume emb_dim_rot
        # Your QuaternionHead signature: QuaternionHead(embedding_dim_rotation)
        # so ensure you instantiate it with emb_dim_rot externally
        # or do it here if you prefer.
        self.w_recon = w_recon
        self.w_siamese = w_siamese

    def mask(self, B: int, mask_ratio: float, device, generator=None):
        self.len_keep = round(self.Tmap_size * self.Smap_size * (1 - mask_ratio))
        f = self.Tmap_size
        s = self.Smap_size
        idx = torch.rand(B, f * s, generator=generator).argsort(dim=1)
        idx = idx[:, :self.len_keep].to(device)
        return torch.zeros(B, f * s, dtype=torch.bool, device=device) \
            .scatter_(dim=1, index=idx, value=True) \
            .view(B, 1, f, s)

    def patchify(self, bchw):
        p = self.downsample_raito
        h = self.Tmap_size
        w = self.Smap_size
        B, C = bchw.shape[:2]
        bchw = bchw.reshape((B, C, h, p, w, 1))
        bchw = torch.einsum('bchpwq->bhwpqc', bchw)
        bln = bchw.reshape((B, h * w, C * p))
        return bln

    def unpatchify(self, bln):
        p = self.downsample_raito
        h = self.Tmap_size
        w = self.Smap_size
        B = bln.shape[0]
        C = bln.shape[-1] // p
        bln = bln.reshape((B, h, w, p, 1, C))
        bln = torch.einsum('bhwpqc->bchpwq', bln)
        bchw = bln.reshape((B, C, h * p, w))
        return bchw


    def recons_loss(self,original_bchw,rec_bchw_1, active_b1fs):
        inp, rec = self.patchify(original_bchw), self.patchify(rec_bchw_1)

        mean = inp.mean(dim=-1, keepdim=True)
        var = (inp.var(dim=-1, keepdim=True) + 1e-6) ** 0.5
        inp_norm = (inp - mean) / var

        l2_loss = ((rec - inp) ** 2).mean(dim=2)

        

        non_active = active_b1fs.logical_not().int().view(active_b1fs.shape[0], -1)
        return l2_loss.mul_(non_active).sum() / (non_active.sum() + 1e-8)


    def D(self, p, z):
        z = z.detach()
        p = F.normalize(p, dim=1)   # normalize over channels C
        z = F.normalize(z, dim=1)
        return 1 - (p * z).sum(dim=1).mean()  # sum over C, mean over B and T

    def forward(
        self,
        views: dict,
        inp_bchw: torch.Tensor,
        corrected_bchw: torch.Tensor = None,
        quat_target: torch.Tensor = None,
        active_b1fs=None,
        vis=False,
        return_dict=True,
    ):
        """
        Args:
            inp_bchw: (B, 1, T, S)
            quat_target: (B, 4), optional
            active_b1fs: optional precomputed mask at feature map resolution
            vis: MaskCAE-like visualization
            return_dict: if False and no quat_target, return recon_loss for backward compat

        Returns:
            - If vis: list of visualization tensors
            - Else:
                * dict with losses and optional quat_pred
                * or recon_loss only (backward compat)
        """
        # Optional padding behavior copied from MaskCAE
        if not self.sup_window_length:
            inp_bchw = F.pad(inp_bchw, pad=(0, 0, 1, 1), mode='replicate')
            views_bchw = {}
            for key in views:
                views_bchw[key] = F.pad(views[key], pad=(0, 0, 1, 1), mode='replicate')


        # 1) Mask grid at feature-map resolution
        if active_b1fs is None:
            active_b1fs = self.mask(inp_bchw.shape[0], 0.3, inp_bchw.device)
            active_views = {}
            for key in views:
                active_views[key] = self.mask(views[key].shape[0], 0.3, inp_bchw.device)

        # 2) Expand mask to input resolution along time
        active_b1hw     = active_b1fs.repeat_interleave(self.downsample_raito, 2)
        views_bchw = {}
        for key in views:
            views_bchw[key + '_hw'] = active_views[key].repeat_interleave(self.downsample_raito, 2)
        masked_bchw     = inp_bchw * active_b1hw
        

        # 3) Shared encode
        h_1 = self.encoder_1d_siamese_1(masked_bchw)  # (B, enc_dim, T_latent)
        h_views = {}
        for key in views:
            masked_view = views[key] * views_bchw[key + '_hw']
            h_views[key] = self.encoder_1d_siamese_1(masked_view)  # (B, enc_dim, T_latent)



        # 4) Two latent spaces via projections
        z_rec_1 = self.proj_rec_1(h_1)  # (B, emb_dim_rec, T_latent)
        z_recs_views = []
        for key in views:
            z_rec_view = self.proj_rec_1(h_views[key])  # (B, emb_dim_rec, T_latent)
            z_recs_views.append(z_rec_view)


        # 5) Reconstruction branch
        rec_bchw_1 = self.decoder_1d(z_rec_1)  # (B, 1, T, S)

        rec_bchws_views = []
        for z_rec_view in z_recs_views:
            rec_bchw_view = self.decoder_1d(z_rec_view)  # (B, 1, T, S)
            rec_bchws_views.append(rec_bchw_view)

        


        #Siamese Loss
        z1 = self.projector(z_rec_1)
        z_views = []
        for z_rec_view in z_recs_views:
            z_view = self.projector(z_rec_view)
            z_views.append(z_view)
        p1 = self.predictor(z1)
        p_views = []
        for z_view in z_views:
            p_view = self.predictor(z_view)
            p_views.append(p_view.mean(dim=2))
        z1v = z1.mean(dim=2)
        siamese_loss = 0.0
        for p_view, z_view in zip(p_views, z_views):
            siamese_loss += self.D(p_view, z1v)
        siamese_loss = siamese_loss / len(views)
        # 6) Masked-only reconstruction loss
        recon_loss = self.recons_loss(inp_bchw, rec_bchw_1, active_b1fs)
        for rec_bchw_view, key in zip(rec_bchws_views, views):
            recon_loss +=self.recons_loss(views[key], rec_bchw_view, active_views[key])
        recon_loss = recon_loss / (1 + len(views))
        # 9) Total



        total = recon_loss + siamese_loss * self.w_siamese

        return {
            "loss": total,
            "recon_loss": recon_loss * self.w_recon,
            "siamese_loss": siamese_loss * self.w_siamese
        }


import torch
import torch.nn as nn
import torch.nn.functional as F

class SiamMaskCAE_views1(nn.Module):
    """
    MaskCAE-style masking + loss, using VQVAE encoder/decoder.
    Extended with:
      - Two latent spaces:
          * z_rec for reconstruction
          * z_rot for quaternion prediction
      - Optional disentanglement loss

    Keeps:
      - 2D patch masking over (time patches x sensors)
      - masked-only reconstruction loss
    """
    def __init__(
        self,
        encoder_1d_siamese_1,
        decoder_1d,
        input_size=(128, 6),
        mask_ratio=0.6,
        sup_window_length=True,

        # latent sizes for the two branches
        emb_dim_rec=None,
        emb_dim_rot=None,

        # loss weights
        w_recon=1.0,
        w_siamese = 1.0
    ):
        super().__init__()
        self.encoder_1d_siamese_1 = encoder_1d_siamese_1
        self.decoder_1d = decoder_1d
        self.quat_helper = QuaternionHelpers()
        

        self.input_size = input_size
        self.mask_ratio = mask_ratio
        self.sup_window_length = sup_window_length

        # NOTE: keep your original attribute name if other code depends on it
        self.downsample_raito = encoder_1d_siamese_1.downsample_ratio
        self.Tmap_size = input_size[0] // self.downsample_raito
        self.Smap_size = input_size[1]

        self.len_keep = round(self.Tmap_size * self.Smap_size * (1 - mask_ratio))

        # Infer encoder embedding dim if possible
        # You may need to replace this with your actual attribute name.
        enc_dim = getattr(encoder_1d_siamese_1, "embedding_dim", None) \
                  or getattr(encoder_1d_siamese_1, "emb_dim", None) \
                  or getattr(encoder_1d_siamese_1, "out_dim", None)

        if enc_dim is None:
            # Fallback: require user to pass sizes explicitly
            # (Still no clarifying question; just a safe default behavior)
            enc_dim = 256

        self.enc_dim = enc_dim

        # Decide branch dims
        self.emb_dim_rec = emb_dim_rec or enc_dim
        self.emb_dim_rot = emb_dim_rot or enc_dim
        # self.quaternion_head = QuaternionHead(embedding_dim_rotation=self.emb_dim_rot) if quaternion_head is None else quaternion_head

        # Two projection heads to form two latent spaces
        self.proj_rec_1 = nn.Sequential(
            nn.Conv1d(enc_dim, self.emb_dim_rec, kernel_size=1)
        )
        
        # Projection layer to reduce concatenated features to decoder input size
        self.concat_proj = nn.Conv1d(self.emb_dim_rec * 2, self.emb_dim_rec, kernel_size=1)

        self.projector = nn.Sequential(
            nn.Conv1d(64, 128, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, 1, bias=True),
        )

        self.predictor = nn.Sequential(
            nn.Conv1d(128, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 128, 1, bias=True),
        )
        # If quaternion head exists, it should consume emb_dim_rot
        # Your QuaternionHead signature: QuaternionHead(embedding_dim_rotation)
        # so ensure you instantiate it with emb_dim_rot externally
        # or do it here if you prefer.
        self.w_recon = w_recon
        self.w_siamese = w_siamese

    def mask(self, B: int, mask_ratio: float, device, generator=None):
        self.len_keep = round(self.Tmap_size * self.Smap_size * (1 - mask_ratio))
        f = self.Tmap_size
        s = self.Smap_size
        idx = torch.rand(B, f * s, generator=generator).argsort(dim=1)
        idx = idx[:, :self.len_keep].to(device)
        return torch.zeros(B, f * s, dtype=torch.bool, device=device) \
            .scatter_(dim=1, index=idx, value=True) \
            .view(B, 1, f, s)

    def patchify(self, bchw):
        p = self.downsample_raito
        h = self.Tmap_size
        w = self.Smap_size
        B, C = bchw.shape[:2]
        bchw = bchw.reshape((B, C, h, p, w, 1))
        bchw = torch.einsum('bchpwq->bhwpqc', bchw)
        bln = bchw.reshape((B, h * w, C * p))
        return bln

    def unpatchify(self, bln):
        p = self.downsample_raito
        h = self.Tmap_size
        w = self.Smap_size
        B = bln.shape[0]
        C = bln.shape[-1] // p
        bln = bln.reshape((B, h, w, p, 1, C))
        bln = torch.einsum('bhwpqc->bchpwq', bln)
        bchw = bln.reshape((B, C, h * p, w))
        return bchw


    def recons_loss(self,original_bchw,rec_bchw_1, active_b1fs):
        inp, rec = self.patchify(original_bchw), self.patchify(rec_bchw_1)

        mean = inp.mean(dim=-1, keepdim=True)
        var = (inp.var(dim=-1, keepdim=True) + 1e-6) ** 0.5
        inp_norm = (inp - mean) / var

        l2_loss = ((rec - inp) ** 2).mean(dim=2)

        

        non_active = active_b1fs.logical_not().int().view(active_b1fs.shape[0], -1)
        return l2_loss.mul_(non_active).sum() / (non_active.sum() + 1e-8)


    def D(self, p, z):
        z = z.detach()
        p = F.normalize(p, dim=1)   # normalize over channels C
        z = F.normalize(z, dim=1)
        return 1 - (p * z).sum(dim=1).mean()  # sum over C, mean over B and T

    def forward(
        self,
        views: dict,
        inp_bchw: torch.Tensor,
        corrected_bchw: torch.Tensor = None,
        quat_target: torch.Tensor = None,
        active_b1fs=None,
        vis=False,
        return_dict=True,
    ):
        """
        Args:
            inp_bchw: (B, 1, T, S)
            quat_target: (B, 4), optional
            active_b1fs: optional precomputed mask at feature map resolution
            vis: MaskCAE-like visualization
            return_dict: if False and no quat_target, return recon_loss for backward compat

        Returns:
            - If vis: list of visualization tensors
            - Else:
                * dict with losses and optional quat_pred
                * or recon_loss only (backward compat)
        """
        # Optional padding behavior copied from MaskCAE
        if not self.sup_window_length:
            inp_bchw = F.pad(inp_bchw, pad=(0, 0, 1, 1), mode='replicate')
            views_bchw = {}
            for key in views:
                views_bchw[key] = F.pad(views[key], pad=(0, 0, 1, 1), mode='replicate')


        # 1) Mask grid at feature-map resolution
        if active_b1fs is None:
            active_b1fs = self.mask(inp_bchw.shape[0], 0.3, inp_bchw.device)
            active_views = {}
            for key in views:
                active_views[key] = self.mask(views[key].shape[0], 0.3, inp_bchw.device)

        # 2) Expand mask to input resolution along time
        active_b1hw     = active_b1fs.repeat_interleave(self.downsample_raito, 2)
        views_bchw = {}
        for key in views:
            views_bchw[key + '_hw'] = active_views[key].repeat_interleave(self.downsample_raito, 2)
        masked_bchw     = inp_bchw * active_b1hw
        

        # 3) Shared encode
        h_1 = self.encoder_1d_siamese_1(masked_bchw)  # (B, enc_dim, T_latent)
        h_views = {}
        for key in views:
            masked_view = views[key] * views_bchw[key + '_hw']
            h_views[key] = self.encoder_1d_siamese_1(masked_view)  # (B, enc_dim, T_latent)



        # 4) Two latent spaces via projections
        z_rec_1 = self.proj_rec_1(h_1)  # (B, emb_dim_rec, T_latent)
        z_recs_views = []
        for key in views:
            z_rec_view = self.proj_rec_1(h_views[key])  # (B, emb_dim_rec, T_latent)
            z_recs_views.append(z_rec_view)


        # 5) Reconstruction branch
        rec_bchw_1 = self.decoder_1d(z_rec_1)  # (B, 1, T, S)

        rec_bchws_views = []
        for z_rec_view in z_recs_views:
            rec_bchw_view = self.decoder_1d(z_rec_view)  # (B, 1, T, S)
            rec_bchws_views.append(rec_bchw_view)

        


        #Siamese Loss
        with torch.no_grad():
            was_training = self.projector.training
            self.projector.eval()

            z1 = self.projector(z_rec_1)

            self.projector.train(was_training)
        z_views = []
        for z_rec_view in z_recs_views:
            z_view = self.projector(z_rec_view)
            z_views.append(z_view)
        p_views = []
        for z_view in z_views:
            p_view = self.predictor(z_view)
            p_views.append(p_view.mean(dim=2))
        z1v = z1.mean(dim=2)
        siamese_loss = 0.0
        for p_view, z_view in zip(p_views, z_views):
            siamese_loss += self.D(p_view, z1v)
        siamese_loss = siamese_loss / len(views)
        # 6) Masked-only reconstruction loss
        recon_loss = self.recons_loss(inp_bchw, rec_bchw_1, active_b1fs)
        for rec_bchw_view, key in zip(rec_bchws_views, views):
            recon_loss +=self.recons_loss(views[key], rec_bchw_view, active_views[key])
        recon_loss = recon_loss / (1 + len(views))
        # 9) Total



        total = recon_loss + siamese_loss * self.w_siamese

        return {
            "loss": total,
            "recon_loss": recon_loss * self.w_recon,
            "siamese_loss": siamese_loss * self.w_siamese
        }




import torch
import torch.nn as nn
import torch.nn.functional as F

class SiamMaskCAE_viewsCovariance(nn.Module):
    """
    MaskCAE-style masking + loss, using VQVAE encoder/decoder.
    Extended with:
      - Two latent spaces:
          * z_rec for reconstruction
          * z_rot for quaternion prediction
      - Optional disentanglement loss

    Keeps:
      - 2D patch masking over (time patches x sensors)
      - masked-only reconstruction loss
    """
    def __init__(
        self,
        encoder_1d_siamese_1,
        decoder_1d,
        input_size=(128, 6),
        mask_ratio=0.6,
        sup_window_length=True,

        # latent sizes for the two branches
        emb_dim_rec=None,
        emb_dim_rot=None,

        # loss weights
        w_recon=1.0,
        w_siamese = 1.0,
        w_cov = 0.1
    ):
        super().__init__()
        self.encoder_1d_siamese_1 = encoder_1d_siamese_1
        self.decoder_1d = decoder_1d
        self.quat_helper = QuaternionHelpers()
        

        self.input_size = input_size
        self.mask_ratio = mask_ratio
        self.sup_window_length = sup_window_length

        # NOTE: keep your original attribute name if other code depends on it
        self.downsample_raito = encoder_1d_siamese_1.downsample_ratio
        self.Tmap_size = input_size[0] // self.downsample_raito
        self.Smap_size = input_size[1]

        self.len_keep = round(self.Tmap_size * self.Smap_size * (1 - mask_ratio))

        # Infer encoder embedding dim if possible
        # You may need to replace this with your actual attribute name.
        enc_dim = getattr(encoder_1d_siamese_1, "embedding_dim", None) \
                  or getattr(encoder_1d_siamese_1, "emb_dim", None) \
                  or getattr(encoder_1d_siamese_1, "out_dim", None)

        if enc_dim is None:
            # Fallback: require user to pass sizes explicitly
            # (Still no clarifying question; just a safe default behavior)
            enc_dim = 256

        self.enc_dim = enc_dim

        # Decide branch dims
        self.emb_dim_rec = emb_dim_rec or enc_dim
        self.emb_dim_rot = emb_dim_rot or enc_dim
        # self.quaternion_head = QuaternionHead(embedding_dim_rotation=self.emb_dim_rot) if quaternion_head is None else quaternion_head

        # Two projection heads to form two latent spaces
        self.proj_rec_1 = nn.Sequential(
            nn.Conv1d(enc_dim, self.emb_dim_rec, kernel_size=1)
        )
        
        # Projection layer to reduce concatenated features to decoder input size
        self.concat_proj = nn.Conv1d(self.emb_dim_rec * 2, self.emb_dim_rec, kernel_size=1)

        self.projector = nn.Sequential(
            nn.Conv1d(64, 128, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, 1, bias=True),
        )

        self.predictor = nn.Sequential(
            nn.Conv1d(128, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 128, 1, bias=True),
        )
        # If quaternion head exists, it should consume emb_dim_rot
        # Your QuaternionHead signature: QuaternionHead(embedding_dim_rotation)
        # so ensure you instantiate it with emb_dim_rot externally
        # or do it here if you prefer.
        self.w_recon = w_recon
        self.w_siamese = w_siamese
        self.w_cov = w_cov

    def mask(self, B: int, mask_ratio: float, device, generator=None):
        self.len_keep = round(self.Tmap_size * self.Smap_size * (1 - mask_ratio))
        f = self.Tmap_size
        s = self.Smap_size
        idx = torch.rand(B, f * s, generator=generator).argsort(dim=1)
        idx = idx[:, :self.len_keep].to(device)
        return torch.zeros(B, f * s, dtype=torch.bool, device=device) \
            .scatter_(dim=1, index=idx, value=True) \
            .view(B, 1, f, s)

    def patchify(self, bchw):
        p = self.downsample_raito
        h = self.Tmap_size
        w = self.Smap_size
        B, C = bchw.shape[:2]
        bchw = bchw.reshape((B, C, h, p, w, 1))
        bchw = torch.einsum('bchpwq->bhwpqc', bchw)
        bln = bchw.reshape((B, h * w, C * p))
        return bln

    def unpatchify(self, bln):
        p = self.downsample_raito
        h = self.Tmap_size
        w = self.Smap_size
        B = bln.shape[0]
        C = bln.shape[-1] // p
        bln = bln.reshape((B, h, w, p, 1, C))
        bln = torch.einsum('bhwpqc->bchpwq', bln)
        bchw = bln.reshape((B, C, h * p, w))
        return bchw


    def recons_loss(self,original_bchw,rec_bchw_1, active_b1fs):
        inp, rec = self.patchify(original_bchw), self.patchify(rec_bchw_1)

        mean = inp.mean(dim=-1, keepdim=True)
        var = (inp.var(dim=-1, keepdim=True) + 1e-6) ** 0.5
        inp_norm = (inp - mean) / var

        l2_loss = ((rec - inp) ** 2).mean(dim=2)

        

        non_active = active_b1fs.logical_not().int().view(active_b1fs.shape[0], -1)
        return l2_loss.mul_(non_active).sum() / (non_active.sum() + 1e-8)


    def D(self, p, z):
        z = z.detach()
        p = F.normalize(p, dim=1)   # normalize over channels C
        z = F.normalize(z, dim=1)
        return 1 - (p * z).sum(dim=1).mean()  # sum over C, mean over B and T

    def forward(
        self,
        views: dict,
        inp_bchw: torch.Tensor,
        corrected_bchw: torch.Tensor = None,
        quat_target: torch.Tensor = None,
        active_b1fs=None,
        vis=False,
        return_dict=True,
    ):
        """
        Args:
            inp_bchw: (B, 1, T, S)
            quat_target: (B, 4), optional
            active_b1fs: optional precomputed mask at feature map resolution
            vis: MaskCAE-like visualization
            return_dict: if False and no quat_target, return recon_loss for backward compat

        Returns:
            - If vis: list of visualization tensors
            - Else:
                * dict with losses and optional quat_pred
                * or recon_loss only (backward compat)
        """
        # Optional padding behavior copied from MaskCAE
        if not self.sup_window_length:
            inp_bchw = F.pad(inp_bchw, pad=(0, 0, 1, 1), mode='replicate')
            views_bchw = {}
            for key in views:
                views_bchw[key] = F.pad(views[key], pad=(0, 0, 1, 1), mode='replicate')


        # 1) Mask grid at feature-map resolution
        if active_b1fs is None:
            active_b1fs = self.mask(inp_bchw.shape[0], 0.3, inp_bchw.device)
            active_views = {}
            for key in views:
                active_views[key] = self.mask(views[key].shape[0], 0.3, inp_bchw.device)

        # 2) Expand mask to input resolution along time
        active_b1hw     = active_b1fs.repeat_interleave(self.downsample_raito, 2)
        views_bchw = {}
        for key in views:
            views_bchw[key + '_hw'] = active_views[key].repeat_interleave(self.downsample_raito, 2)
        masked_bchw     = inp_bchw * active_b1hw
        

        # 3) Shared encode
        h_1 = self.encoder_1d_siamese_1(masked_bchw)  # (B, enc_dim, T_latent)
        h_views = {}
        for key in views:
            masked_view = views[key] * views_bchw[key + '_hw']
            h_views[key] = self.encoder_1d_siamese_1(masked_view)  # (B, enc_dim, T_latent)



        # 4) Two latent spaces via projections
        z_rec_1 = self.proj_rec_1(h_1)  # (B, emb_dim_rec, T_latent)
        z_recs_views = []
        for key in views:
            z_rec_view = self.proj_rec_1(h_views[key])  # (B, emb_dim_rec, T_latent)
            z_recs_views.append(z_rec_view)


        # 5) Reconstruction branch
        rec_bchw_1 = self.decoder_1d(z_rec_1)  # (B, 1, T, S)

        rec_bchws_views = []
        for z_rec_view in z_recs_views:
            rec_bchw_view = self.decoder_1d(z_rec_view)  # (B, 1, T, S)
            rec_bchws_views.append(rec_bchw_view)

        


        #Siamese Loss
        with torch.no_grad():
            was_training = self.projector.training
            self.projector.eval()

            z1 = self.projector(z_rec_1)

            self.projector.train(was_training)
        z_views = []
        z_views_pooled = []
        for z_rec_view in z_recs_views:
            z_view = self.projector(z_rec_view)
            z_views.append(z_view)
            z_views_pooled.append(z_view.mean(dim=2))
        p_views = []
        for z_view in z_views:
            p_view = self.predictor(z_view)
            p_views.append(p_view.mean(dim=2))
        z1v = z1.mean(dim=2)
        siamese_loss = 0.0
        for p_view, z_view in zip(p_views, z_views):
            siamese_loss += self.D(p_view, z1v)
        siamese_loss = siamese_loss / len(views)
        # 6) Masked-only reconstruction loss
        recon_loss = self.recons_loss(inp_bchw, rec_bchw_1, active_b1fs)
        for rec_bchw_view, key in zip(rec_bchws_views, views):
            recon_loss +=self.recons_loss(views[key], rec_bchw_view, active_views[key])
        recon_loss = recon_loss / (1 + len(views))
        # 9) Total

        z_all = torch.cat([z1v] + z_views_pooled, dim=0)  # (B*(V),D)

        z0 = z_all - z_all.mean(0)
        cov = (z0.T @ z0) / (z0.shape[0]-1)
        off = cov - torch.diag(torch.diagonal(cov))
        total += self.w_cov * (off**2).mean()



        total = recon_loss + siamese_loss * self.w_siamese

        return {
            "loss": total,
            "recon_loss": recon_loss * self.w_recon,
            "siamese_loss": siamese_loss * self.w_siamese
        }



import torch
import torch.nn as nn
import torch.nn.functional as F

class FullySiamMaskCAE_views(nn.Module):
    """
    MaskCAE-style masking + loss, using VQVAE encoder/decoder.
    Extended with:
      - Two latent spaces:
          * z_rec for reconstruction
          * z_rot for quaternion prediction
      - Optional disentanglement loss

    Keeps:
      - 2D patch masking over (time patches x sensors)
      - masked-only reconstruction loss
    """
    def __init__(
        self,
        encoder_1d_siamese_1,
        decoder_1d,
        input_size=(128, 6),
        mask_ratio=0.6,
        sup_window_length=True,

        # latent sizes for the two branches
        emb_dim_rec=None,
        emb_dim_rot=None,

        # loss weights
        w_recon=1.0,
        w_siamese = 1.0
    ):
        super().__init__()
        self.encoder_1d_siamese_1 = encoder_1d_siamese_1
        self.decoder_1d = decoder_1d
        self.quat_helper = QuaternionHelpers()
        

        self.input_size = input_size
        self.mask_ratio = mask_ratio
        self.sup_window_length = sup_window_length

        # NOTE: keep your original attribute name if other code depends on it
        self.downsample_raito = encoder_1d_siamese_1.downsample_ratio
        self.Tmap_size = input_size[0] // self.downsample_raito
        self.Smap_size = input_size[1]

        self.len_keep = round(self.Tmap_size * self.Smap_size * (1 - mask_ratio))

        # Infer encoder embedding dim if possible
        # You may need to replace this with your actual attribute name.
        enc_dim = getattr(encoder_1d_siamese_1, "embedding_dim", None) \
                  or getattr(encoder_1d_siamese_1, "emb_dim", None) \
                  or getattr(encoder_1d_siamese_1, "out_dim", None)

        if enc_dim is None:
            # Fallback: require user to pass sizes explicitly
            # (Still no clarifying question; just a safe default behavior)
            enc_dim = 256

        self.enc_dim = enc_dim

        # Decide branch dims
        self.emb_dim_rec = emb_dim_rec or enc_dim
        self.emb_dim_rot = emb_dim_rot or enc_dim
        # self.quaternion_head = QuaternionHead(embedding_dim_rotation=self.emb_dim_rot) if quaternion_head is None else quaternion_head

        # Two projection heads to form two latent spaces
        self.proj_rec_1 = nn.Sequential(
            nn.Conv1d(enc_dim, self.emb_dim_rec, kernel_size=1)
        )
        
        # Projection layer to reduce concatenated features to decoder input size
        self.concat_proj = nn.Conv1d(self.emb_dim_rec * 2, self.emb_dim_rec, kernel_size=1)

        self.projector = nn.Sequential(
            nn.Conv1d(64, 128, 1, bias=False),
            nn.ReLU(),
            nn.Conv1d(128, 128, 1, bias=True),
        )

        self.predictor = nn.Sequential(
            nn.Conv1d(128, 256, 1, bias=False),
            nn.ReLU(),
            nn.Conv1d(256, 128, 1, bias=True),
        )
        # If quaternion head exists, it should consume emb_dim_rot
        # Your QuaternionHead signature: QuaternionHead(embedding_dim_rotation)
        # so ensure you instantiate it with emb_dim_rot externally
        # or do it here if you prefer.
        self.w_recon = w_recon
        self.w_siamese = w_siamese

    def mask(self, B: int, mask_ratio: float, device, generator=None):
        self.len_keep = round(self.Tmap_size * self.Smap_size * (1 - mask_ratio))
        f = self.Tmap_size
        s = self.Smap_size
        idx = torch.rand(B, f * s, generator=generator).argsort(dim=1)
        idx = idx[:, :self.len_keep].to(device)
        return torch.zeros(B, f * s, dtype=torch.bool, device=device) \
            .scatter_(dim=1, index=idx, value=True) \
            .view(B, 1, f, s)

    def patchify(self, bchw):
        p = self.downsample_raito
        h = self.Tmap_size
        w = self.Smap_size
        B, C = bchw.shape[:2]
        bchw = bchw.reshape((B, C, h, p, w, 1))
        bchw = torch.einsum('bchpwq->bhwpqc', bchw)
        bln = bchw.reshape((B, h * w, C * p))
        return bln

    def unpatchify(self, bln):
        p = self.downsample_raito
        h = self.Tmap_size
        w = self.Smap_size
        B = bln.shape[0]
        C = bln.shape[-1] // p
        bln = bln.reshape((B, h, w, p, 1, C))
        bln = torch.einsum('bhwpqc->bchpwq', bln)
        bchw = bln.reshape((B, C, h * p, w))
        return bchw


    def recons_loss(self,original_bchw,rec_bchw_1, active_b1fs):
        inp, rec = self.patchify(original_bchw), self.patchify(rec_bchw_1)

        mean = inp.mean(dim=-1, keepdim=True)
        var = (inp.var(dim=-1, keepdim=True) + 1e-6) ** 0.5
        inp_norm = (inp - mean) / var

        l2_loss = ((rec - inp) ** 2).mean(dim=2)

        

        non_active = active_b1fs.logical_not().int().view(active_b1fs.shape[0], -1)
        return l2_loss.mul_(non_active).sum() / (non_active.sum() + 1e-8)


    def D(self, p, z):
        z = z.detach()
        p = F.normalize(p, dim=1)   # normalize over channels C
        z = F.normalize(z, dim=1)
        return 1 - (p * z).sum(dim=1).mean()  # sum over C, mean over B and T

    def forward(
        self,
        views: dict,
        inp_bchw: torch.Tensor,
        corrected_bchw: torch.Tensor = None,
        quat_target: torch.Tensor = None,
        active_b1fs=None,
        vis=False,
        return_dict=True,
    ):
        """
        Args:
            inp_bchw: (B, 1, T, S)
            quat_target: (B, 4), optional
            active_b1fs: optional precomputed mask at feature map resolution
            vis: MaskCAE-like visualization
            return_dict: if False and no quat_target, return recon_loss for backward compat

        Returns:
            - If vis: list of visualization tensors
            - Else:
                * dict with losses and optional quat_pred
                * or recon_loss only (backward compat)
        """
        # Optional padding behavior copied from MaskCAE
        if not self.sup_window_length:
            inp_bchw = F.pad(inp_bchw, pad=(0, 0, 1, 1), mode='replicate')
            views_bchw = {}
            for key in views:
                views_bchw[key] = F.pad(views[key], pad=(0, 0, 1, 1), mode='replicate')


        # 1) Mask grid at feature-map resolution
        if active_b1fs is None:
            active_b1fs = self.mask(inp_bchw.shape[0], 0.3, inp_bchw.device)
            active_views = {}
            for key in views:
                active_views[key] = self.mask(views[key].shape[0], 0.3, inp_bchw.device)

        # 2) Expand mask to input resolution along time
        active_b1hw     = active_b1fs.repeat_interleave(self.downsample_raito, 2)
        views_bchw = {}
        for key in views:
            views_bchw[key + '_hw'] = active_views[key].repeat_interleave(self.downsample_raito, 2)
        masked_bchw     = inp_bchw * active_b1hw
        

        # 3) Shared encode
        h_1 = self.encoder_1d_siamese_1(masked_bchw)  # (B, enc_dim, T_latent)
        h_views = {}
        for key in views:
            masked_view = views[key] * views_bchw[key + '_hw']
            h_views[key] = self.encoder_1d_siamese_1(masked_view)  # (B, enc_dim, T_latent)



        # 4) Two latent spaces via projections
        z_rec_1 = self.proj_rec_1(h_1)  # (B, emb_dim_rec, T_latent)
        z_recs_views = []
        for key in views:
            z_rec_view = self.proj_rec_1(h_views[key])  # (B, emb_dim_rec, T_latent)
            z_recs_views.append(z_rec_view)


        # 5) Reconstruction branch
        rec_bchw_1 = self.decoder_1d(z_rec_1)  # (B, 1, T, S)

        rec_bchws_views = []
        for z_rec_view in z_recs_views:
            rec_bchw_view = self.decoder_1d(z_rec_view)  # (B, 1, T, S)
            rec_bchws_views.append(rec_bchw_view)

        


        #Siamese Loss
        z1 = self.projector(z_rec_1)
        z_views = []
        for z_rec_view in z_recs_views:
            z_view = self.projector(z_rec_view)
            z_views.append(z_view)
        p1 = self.predictor(z1)
        p_views = []
        for z_view in z_views:
            p_view = self.predictor(z_view)
            p_views.append(p_view.mean(dim=2))
        z1v = z1.mean(dim=2)
        siamese_loss = 0.0
        for p_view, z_view in zip(p_views, z_views):
            p2 = self.predictor(z_view).mean(dim=2)         # (B,C,T)
            siamese_loss += 0.5 * (self.D(p1.mean(dim=2), z_view.mean(dim=2)) + self.D(p2, z1.mean(dim=2)))
        siamese_loss = siamese_loss / len(views)
        # 6) Masked-only reconstruction loss
        recon_loss = self.recons_loss(inp_bchw, rec_bchw_1, active_b1fs)
        for rec_bchw_view, key in zip(rec_bchws_views, views):
            recon_loss +=self.recons_loss(views[key], rec_bchw_view, active_views[key])
        recon_loss = recon_loss / (1 + len(views))
        # 9) Total



        total = recon_loss + siamese_loss * self.w_siamese

        return {
            "loss": total,
            "recon_loss": recon_loss * self.w_recon,
            "siamese_loss": siamese_loss * self.w_siamese
        }



import torch
import torch.nn as nn
import torch.nn.functional as F

class SiamMaskCAE_views_Gramm(nn.Module):
    """
    MaskCAE-style masking + loss, using VQVAE encoder/decoder.
    Extended with:
      - Two latent spaces:
          * z_rec for reconstruction
          * z_rot for quaternion prediction
      - Optional disentanglement loss

    Keeps:
      - 2D patch masking over (time patches x sensors)
      - masked-only reconstruction loss
    """
    def __init__(
        self,
        encoder_1d_siamese_1,
        decoder_1d,
        input_size=(128, 6),
        mask_ratio=0.6,
        sup_window_length=True,

        # latent sizes for the two branches
        emb_dim_rec=None,
        emb_dim_rot=None,

        # loss weights
        w_recon=1.0,
        w_siamese = 1.0
    ):
        super().__init__()
        self.encoder_1d_siamese_1 = encoder_1d_siamese_1
        self.decoder_1d = decoder_1d
        self.quat_helper = QuaternionHelpers()
        

        self.input_size = input_size
        self.mask_ratio = mask_ratio
        self.sup_window_length = sup_window_length

        # NOTE: keep your original attribute name if other code depends on it
        self.downsample_raito = encoder_1d_siamese_1.downsample_ratio
        self.Tmap_size = input_size[0] // self.downsample_raito
        self.Smap_size = input_size[1]

        self.len_keep = round(self.Tmap_size * self.Smap_size * (1 - mask_ratio))

        # Infer encoder embedding dim if possible
        # You may need to replace this with your actual attribute name.
        enc_dim = getattr(encoder_1d_siamese_1, "embedding_dim", None) \
                  or getattr(encoder_1d_siamese_1, "emb_dim", None) \
                  or getattr(encoder_1d_siamese_1, "out_dim", None)

        if enc_dim is None:
            # Fallback: require user to pass sizes explicitly
            # (Still no clarifying question; just a safe default behavior)
            enc_dim = 256

        self.enc_dim = enc_dim

        # Decide branch dims
        self.emb_dim_rec = emb_dim_rec or enc_dim
        self.emb_dim_rot = emb_dim_rot or enc_dim
        # self.quaternion_head = QuaternionHead(embedding_dim_rotation=self.emb_dim_rot) if quaternion_head is None else quaternion_head

        # Two projection heads to form two latent spaces
        self.proj_rec_1 = nn.Sequential(
            nn.Conv1d(enc_dim, self.emb_dim_rec, kernel_size=1)
        )
        
        # Projection layer to reduce concatenated features to decoder input size
        self.concat_proj = nn.Conv1d(self.emb_dim_rec * 2, self.emb_dim_rec, kernel_size=1)

        self.projector = nn.Sequential(
            nn.Conv1d(64, 128, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, 1, bias=True),
        )

        self.predictor = nn.Sequential(
            nn.Conv1d(128, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 128, 1, bias=True),
        )
        # If quaternion head exists, it should consume emb_dim_rot
        # Your QuaternionHead signature: QuaternionHead(embedding_dim_rotation)
        # so ensure you instantiate it with emb_dim_rot externally
        # or do it here if you prefer.
        self.w_recon = w_recon
        self.w_siamese = w_siamese

    def mask(self, B: int, mask_ratio: float, device, generator=None):
        self.len_keep = round(self.Tmap_size * self.Smap_size * (1 - mask_ratio))
        f = self.Tmap_size
        s = self.Smap_size
        idx = torch.rand(B, f * s, generator=generator).argsort(dim=1)
        idx = idx[:, :self.len_keep].to(device)
        return torch.zeros(B, f * s, dtype=torch.bool, device=device) \
            .scatter_(dim=1, index=idx, value=True) \
            .view(B, 1, f, s)

    def patchify(self, bchw):
        p = self.downsample_raito
        h = self.Tmap_size
        w = self.Smap_size
        B, C = bchw.shape[:2]
        bchw = bchw.reshape((B, C, h, p, w, 1))
        bchw = torch.einsum('bchpwq->bhwpqc', bchw)
        bln = bchw.reshape((B, h * w, C * p))
        return bln

    def unpatchify(self, bln):
        p = self.downsample_raito
        h = self.Tmap_size
        w = self.Smap_size
        B = bln.shape[0]
        C = bln.shape[-1] // p
        bln = bln.reshape((B, h, w, p, 1, C))
        bln = torch.einsum('bhwpqc->bchpwq', bln)
        bchw = bln.reshape((B, C, h * p, w))
        return bchw


    def recons_loss(self,original_bchw,rec_bchw_1, active_b1fs):
        inp, rec = self.patchify(original_bchw), self.patchify(rec_bchw_1)

        mean = inp.mean(dim=-1, keepdim=True)
        var = (inp.var(dim=-1, keepdim=True) + 1e-6) ** 0.5
        inp_norm = (inp - mean) / var

        l2_loss = ((rec - inp) ** 2).mean(dim=2)

        

        non_active = active_b1fs.logical_not().int().view(active_b1fs.shape[0], -1)
        return l2_loss.mul_(non_active).sum() / (non_active.sum() + 1e-8)


    def temporal_gram_loss(self, z1, z2):
        # z1,z2: (B,C,T)
        z1n = F.normalize(z1, dim=1)     # normalize over channels
        z2n = F.normalize(z2, dim=1)

        # time-time similarity matrices: (B,T,T)
        G1 = torch.bmm(z1n.transpose(1,2), z1n)
        G2 = torch.bmm(z2n.transpose(1,2), z2n)

        return F.mse_loss(G1, G2)

    def D(self, p, z):
        z = z.detach()
        p = F.normalize(p, dim=1)   # normalize over channels C
        z = F.normalize(z, dim=1)
        return 1 - (p * z).sum(dim=1).mean()  # sum over C, mean over B and T

    def forward(
        self,
        views: dict,
        inp_bchw: torch.Tensor,
        corrected_bchw: torch.Tensor = None,
        quat_target: torch.Tensor = None,
        active_b1fs=None,
        vis=False,
        return_dict=True,
    ):
        """
        Args:
            inp_bchw: (B, 1, T, S)
            quat_target: (B, 4), optional
            active_b1fs: optional precomputed mask at feature map resolution
            vis: MaskCAE-like visualization
            return_dict: if False and no quat_target, return recon_loss for backward compat

        Returns:
            - If vis: list of visualization tensors
            - Else:
                * dict with losses and optional quat_pred
                * or recon_loss only (backward compat)
        """
        # Optional padding behavior copied from MaskCAE
        if not self.sup_window_length:
            inp_bchw = F.pad(inp_bchw, pad=(0, 0, 1, 1), mode='replicate')
            views_bchw = {}
            for key in views:
                views_bchw[key] = F.pad(views[key], pad=(0, 0, 1, 1), mode='replicate')


        # 1) Mask grid at feature-map resolution
        if active_b1fs is None:
            active_b1fs = self.mask(inp_bchw.shape[0], 0.3, inp_bchw.device)
            active_views = {}
            for key in views:
                active_views[key] = self.mask(views[key].shape[0], 0.3, inp_bchw.device)

        # 2) Expand mask to input resolution along time
        active_b1hw     = active_b1fs.repeat_interleave(self.downsample_raito, 2)
        views_bchw = {}
        for key in views:
            views_bchw[key + '_hw'] = active_views[key].repeat_interleave(self.downsample_raito, 2)
        masked_bchw     = inp_bchw * active_b1hw
        

        # 3) Shared encode
        h_1 = self.encoder_1d_siamese_1(masked_bchw)  # (B, enc_dim, T_latent)
        h_views = {}
        for key in views:
            masked_view = views[key] * views_bchw[key + '_hw']
            h_views[key] = self.encoder_1d_siamese_1(masked_view)  # (B, enc_dim, T_latent)



        # 4) Two latent spaces via projections
        z_rec_1 = self.proj_rec_1(h_1)  # (B, emb_dim_rec, T_latent)
        z_recs_views = []
        for key in views:
            z_rec_view = self.proj_rec_1(h_views[key])  # (B, emb_dim_rec, T_latent)
            z_recs_views.append(z_rec_view)


        # 5) Reconstruction branch
        rec_bchw_1 = self.decoder_1d(z_rec_1)  # (B, 1, T, S)

        rec_bchws_views = []
        for z_rec_view in z_recs_views:
            rec_bchw_view = self.decoder_1d(z_rec_view)  # (B, 1, T, S)
            rec_bchws_views.append(rec_bchw_view)

        


        #Siamese Loss
        z1 = self.projector(z_rec_1)
        z_views = []
        for z_rec_view in z_recs_views:
            z_view = self.projector(z_rec_view)
            z_views.append(z_view)
        p1 = self.predictor(z1)
        p_views = []
        for z_view in z_views:
            p_view = self.predictor(z_view)
            p_views.append(p_view.mean(dim=2))
        z1v = z1.mean(dim=2)
        siamese_loss = 0.0
        gramm_loss = 0.0
        for p_view, z_view in zip(p_views, z_views):
            siamese_loss += self.D(p_view, z1v)
            gramm_loss += self.temporal_gram_loss(z1, z_view)
        siamese_loss = siamese_loss / len(views)
        gramm_loss = gramm_loss / len(views)
        # 6) Masked-only reconstruction loss
        recon_loss = self.recons_loss(inp_bchw, rec_bchw_1, active_b1fs)
        for rec_bchw_view, key in zip(rec_bchws_views, views):
            recon_loss +=self.recons_loss(views[key], rec_bchw_view, active_views[key])
        recon_loss = recon_loss / (1 + len(views))
        # 9) Total

        print(f"The gramm loss is {gramm_loss.item()}")



        total = recon_loss + siamese_loss * self.w_siamese + gramm_loss * 10.0

        return {
            "loss": total,
            "recon_loss": recon_loss * self.w_recon,
            "siamese_loss": siamese_loss * self.w_siamese
        }
