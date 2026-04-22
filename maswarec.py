import torch
import math
from torch import nn
from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.layers import TransformerEncoder, FeatureSeqEmbLayer
from recbole.model.loss import BPRLoss
import torch.nn.functional as F
from thop import profile
from mamba_ssm import Mamba


class MaSwaRec(SequentialRecommender):
    def __init__(self, config, dataset):
        super(MaSwaRec, self).__init__(config, dataset)
        self.n_layers = config['n_layers']
        self.n_heads = config['n_heads']
        self.hidden_size = config['hidden_size']
        self.dropout_prob = config['dropout_prob']
        self.d_state = config["d_state"]
        self.d_conv = config["d_conv"]
        self.expand = config["expand"]
        self.window_size = config["window_size"]
        self.causal = config["Causal"]
        self.selected_features = config['selected_features']
        self.pooling_mode = config['pooling_mode']
        self.num_features = len(self.selected_features)
        self.item_embedding = nn.Embedding(self.n_items, self.hidden_size, padding_idx=0)
        self.feature_embed_layer = FeatureSeqEmbLayer(
            dataset, self.hidden_size, self.selected_features,
            self.pooling_mode, config['device']
        )
        self.feature_fusion = nn.Linear(2 * self.hidden_size, self.hidden_size)
        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(self.dropout_prob)
        self.MaSwa_layers = nn.ModuleList([
            MASWALayers(
                hidden_size=self.hidden_size,
                d_state=self.d_state,
                d_conv=self.d_conv,
                expand=self.expand,
                dropout_prob=self.dropout_prob,
                window_size=self.window_size,
                num_heads=self.n_heads,
                causal=self.causal
            )
            for _ in range(self.n_layers)
        ])
        # 损失函数
        self.loss_type = config['loss_type']
        if self.loss_type == 'BPR':
            self.loss_fct = BPRLoss()
        elif self.loss_type == 'CE':
            self.loss_fct = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError("Loss type must be BPR or CE!")
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def forward(self, item_seq, item_seq_len):
        fused_emb = self._fuse_features(item_seq, item_seq_len)
        for MASWA_layer in self.MaSwa_layers:
            fused_emb = MASWA_layer(fused_emb)
        output = self.gather_indexes(fused_emb, item_seq_len - 1)
        return output

    def _fuse_features(self, item_seq, item_seq_len):
        item_emb = self.item_embedding(item_seq)
        sparse_emb, dense_emb = self.feature_embed_layer(None, item_seq)
        sparse_emb = sparse_emb['item'] if sparse_emb else None
        dense_emb = dense_emb['item'] if dense_emb else None
        feature_embs = []
        if sparse_emb is not None:
            feature_embs.append(sparse_emb.sum(dim=2))  # 沿特征维度求和
        if dense_emb is not None:
            feature_embs.append(dense_emb.sum(dim=2))
        if len(feature_embs) > 0:
            all_features = torch.cat([item_emb] + feature_embs, dim=-1)
            fused_emb = self.feature_fusion(all_features)  # 投影到hidden_size

        else:
            fused_emb = item_emb
        fused_emb = self.LayerNorm(fused_emb + item_emb)
        fused_emb = self.dropout(fused_emb)
        return fused_emb

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        pos_items = interaction[self.POS_ITEM_ID]
        if self.loss_type == "BPR":
            neg_items = interaction[self.NEG_ITEM_ID]
            pos_items_emb = self.item_embedding(pos_items)
            neg_items_emb = self.item_embedding(neg_items)
            pos_score = torch.sum(seq_output * pos_items_emb, dim=-1)  # [B]
            neg_score = torch.sum(seq_output * neg_items_emb, dim=-1)  # [B]
            loss = self.loss_fct(pos_score, neg_score)
            return loss
        else:  # self.loss_type = 'CE'
            test_item_emb = self.item_embedding.weight
            logits = torch.matmul(seq_output, test_item_emb.transpose(0, 1))
            loss = self.loss_fct(logits, pos_items)
            return loss

    def predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        test_item = interaction[self.ITEM_ID]
        seq_output = self.forward(item_seq, item_seq_len)
        test_item_emb = self.item_embedding(test_item)
        scores = torch.mul(seq_output, test_item_emb).sum(dim=1)
        return scores

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        test_items_emb = self.item_embedding.weight
        scores = torch.matmul(seq_output, test_items_emb.transpose(0, 1))
        return scores


class MASWALayers(nn.Module):
    def __init__(self, hidden_size, d_state, d_conv, expand,
                 dropout_prob, window_size, num_heads, causal):
        super(MASWALayers, self).__init__()
        self.mamba = Mamba(
            d_model=hidden_size,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.swalayer = SlidingWindowAttention(
            d_model=hidden_size,
            num_heads=num_heads,
            window_size=window_size,
            causal=causal
        )
        self.fusion_gate = nn.Linear(2 * hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout_prob)
        self.layer_norm0 = nn.LayerNorm(hidden_size, eps=1e-12)
        self.layer_norm1 = nn.LayerNorm(hidden_size, eps=1e-12)
        self.layer_norm2 = nn.LayerNorm(hidden_size, eps=1e-12)
        self.expert1 = Expert(hidden_size=hidden_size)
        self.expert2 = Expert(hidden_size=hidden_size)
        self.layer_norm3 = nn.LayerNorm(hidden_size, eps=1e-12)

    def forward(self, input_tensor):
        B, L, _ = input_tensor.size()
        long_term = self.mamba(input_tensor)
        short_term = self.swalayer(input_tensor)
        common = long_term * short_term
        common = common + 0.4 * (long_term + short_term)
        common = self.layer_norm0(common)
        expert1_input = self.layer_norm1(self.dropout(short_term) + common + input_tensor)
        expert2_input = self.layer_norm2(self.dropout(long_term) + common + input_tensor)
        expert1_out = self.expert1(expert1_input)
        expert2_out = self.expert2(expert2_input)
        gate_input = torch.cat([expert1_out, expert2_out], dim=-1)
        gate = torch.sigmoid(self.fusion_gate(gate_input) / 0.5)
        moe_out = gate * expert2_out + (1 - gate) * expert1_out
        output = self.layer_norm3(self.dropout(moe_out) + input_tensor)
        return output


class SlidingWindowAttention(nn.Module):
    def __init__(self, d_model, num_heads, window_size, causal):
        super(SlidingWindowAttention, self).__init__()

        assert d_model % num_heads == 0, \
            "hidden_size must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.window_size = window_size
        self.depth = d_model // num_heads
        self.causal = causal
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.scale = self.depth ** -0.5

    def forward(self, x):
        B, L, D = x.size()

        Q = self.q_linear(x)
        K = self.k_linear(x)
        V = self.v_linear(x)

        Q = Q.view(B, L, self.num_heads, self.depth).transpose(1, 2)
        K = K.view(B, L, self.num_heads, self.depth).transpose(1, 2)
        V = V.view(B, L, self.num_heads, self.depth).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # [B,H,L,L]
        # === 构建滑动窗口掩码 ===
        idxs = torch.arange(L, device=x.device)
        distance = idxs[None, :] - idxs[:, None]  # [L, L], distance[i, j] = i - j

        if self.causal:
            # 因果：只允许 j <= i 且 i - j <= window_size → j >= i - window_size
            mask = (distance >= 0) & (distance <= self.window_size)
        else:
            # 非因果：|i - j| <= window_size // 2
            half_win = self.window_size // 2
            mask = torch.abs(distance) <= half_win

        # 扩展 mask 到 batch 和 head 维度
        mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, L, L]
        scores = scores.masked_fill(~mask, float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn, V)
        context = context.transpose(1, 2).contiguous().view(B, L, D)
        return context


class Expert(nn.Module):
    def __init__(self, hidden_size):
        super(Expert, self).__init__()
        self.dense_1 = nn.Linear(hidden_size, 4 * hidden_size)
        self.act = nn.GELU()
        self.dense_2 = nn.Linear(4 * hidden_size, hidden_size)

    def forward(self, x):
        x = self.dense_1(x)
        x = self.act(x)
        x = self.dense_2(x)
        return x
