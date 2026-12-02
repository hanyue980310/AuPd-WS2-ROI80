"""MRDM graph used by the frozen AuPd experimental checkpoint.

Adapted from the original model_notebook.py used by the experimental run.
Model construction and model compilation are both explicit.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers as L, models as M


class PolarPE(L.Layer):
    """
    Polar positional encoding on an HxW token grid (e.g., 8x8).
    Produces D-dim encoding from (r, theta) per grid cell and adds to tokens.
    Input: tokens [B, H*W, D]
    """
    def __init__(self, H=8, W=8, D=64, name=None):
        super().__init__(name=name)
        self.H, self.W, self.D = H, W, D
        self.proj = L.Dense(D)

        # Precompute r, theta in numpy for stability; store as tf constants in build
        yy, xx = np.meshgrid(np.arange(self.H), np.arange(self.W), indexing='ij')
        cy, cx = (self.H - 1) / 2.0, (self.W - 1) / 2.0
        rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / max(cy, cx + 1e-6)
        tt = np.arctan2(yy - cy, xx - cx)  # [-pi, pi]
        self._rr_np = rr.astype(np.float32)
        self._tt_np = tt.astype(np.float32)

    def build(self, input_shape):
        # Shape: [H*W, 1]
        rr = tf.constant(self._rr_np.reshape(-1, 1), dtype=tf.float32)
        tt = tf.constant(self._tt_np.reshape(-1, 1), dtype=tf.float32)
        # Features: [H*W, 4] = [r, theta, sin, cos]
        feats = tf.concat([rr, tt, tf.sin(tt), tf.cos(tt)], axis=-1)
        self.pe_feats = feats  # [H*W, 4]
        super().build(input_shape)

    def call(self, tokens):
        # tokens: [B, H*W, D]
        B = tf.shape(tokens)[0]
        pe = self.proj(self.pe_feats)  # [H*W, D]
        pe = tf.expand_dims(pe, 0)     # [1, H*W, D]
        pe = tf.tile(pe, [B, 1, 1])    # [B, H*W, D]
        return tokens + pe


class RadialGate(L.Layer):
    """
    Radial gate g(r) on HxW grid to emphasize outer annulus.
    Input/Output: feature map [B, H, W, C]
    """
    def __init__(self, H=8, W=8, r_bias=0.6, steep=10.0, name=None):
        super().__init__(name=name)
        self.H, self.W = H, W
        self.r_bias = r_bias
        self.steep = steep
        yy, xx = np.meshgrid(np.arange(self.H), np.arange(self.W), indexing='ij')
        cy, cx = (self.H - 1) / 2.0, (self.W - 1) / 2.0
        rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / max(cy, cx + 1e-6)
        self._rr_np = rr.astype(np.float32)

    def build(self, input_shape):
        rr = tf.constant(self._rr_np, dtype=tf.float32)  # [H, W]
        # Logistic gate focusing on r >= r_bias
        gate = 1.0 / (1.0 + tf.exp(-self.steep * (rr - self.r_bias)))
        gate = tf.reshape(gate, [1, self.H, self.W, 1])
        self.gate = gate
        super().build(input_shape)

    def call(self, x):
        return x * self.gate


class RingBandpass2D(L.Layer):
    """
    Depthwise 3x3 conv with a fixed ring mask [r_min, r_max] on an HxW grid.
    Residual: y = x + dwconv(x) * mask
    """
    def __init__(self, H=8, W=8, r_min=0.5, r_max=1.0, name=None):
        super().__init__(name=name)
        self.H, self.W = H, W
        self.r_min, self.r_max = r_min, r_max
        self.dw = L.DepthwiseConv2D(3, padding='same')

    def build(self, input_shape):
        yy, xx = tf.meshgrid(tf.range(self.H, dtype=tf.float32),
                             tf.range(self.W, dtype=tf.float32),
                             indexing='ij')
        cy, cx = (self.H - 1) / 2.0, (self.W - 1) / 2.0
        rr = tf.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / tf.maximum(cy, cx + 1e-6)
        mask = tf.where((rr >= self.r_min) & (rr <= self.r_max), 1.0, 0.0)
        mask = tf.reshape(mask, [1, self.H, self.W, 1])
        self.mask = mask
        super().build(input_shape)

    def call(self, x):
        y = self.dw(x)
        return x + y * self.mask


def transformer_block(tokens, dim=64, heads=4, mlp=128,
                      attn_drop=0.1, mlp_drop=0.1, name=None):
    """
    Pre-LN Transformer block with dropout at attention and MLP.
    tokens: [B, N, D]
    """
    with tf.name_scope(name or "TransformerBlock"):
        x = L.LayerNormalization(name=f'{name}_preln' if name else None)(tokens)
        attn = L.MultiHeadAttention(
            num_heads=heads,
            key_dim=dim // heads,
            dropout=attn_drop,                    # <--- attention dropout
            name=f'{name}_mha' if name else None
        )(x, x)
        attn = L.Dropout(attn_drop, name=f'{name}_attn_do' if name else None)(attn)  # <--- post-attn dropout
        x = L.Add()([tokens, attn])

        y = L.LayerNormalization(name=f'{name}_postln' if name else None)(x)
        y = L.Dense(mlp, activation='gelu', name=f'{name}_mlp1' if name else None)(y)
        y = L.Dropout(mlp_drop, name=f'{name}_mlp1_do' if name else None)(y)         # <--- MLP dropout
        y = L.Dense(dim, name=f'{name}_mlp2' if name else None)(y)
        y = L.Dropout(mlp_drop, name=f'{name}_mlp2_do' if name else None)(y)         # <--- MLP dropout
        out = L.Add()([x, y])
        return out


# ============== Branches ==============
def LF_CNN_branch(x, name='LF_branch', conv_drop=0.1, aspp_drop=0.1, se_spatial_drop=0.05):
    """
    Low-frequency CNN path: 32x32x1 -> 8x8x96 with dropout.
    """
    with tf.name_scope(name):
        h = L.Conv2D(32, 3, strides=2, padding='same', activation='relu', name='LF_conv1')(x)   # 16x16
        h = L.Dropout(conv_drop, name='LF_conv1_do')(h)

        h = L.Conv2D(64, 3, strides=2, padding='same', activation='relu', name='LF_conv2')(h)   # 8x8
        h = L.Dropout(conv_drop, name='LF_conv2_do')(h)

        def aspp_res(h_in, c=96, name='LF_aspp'):
            b1 = L.Conv2D(c, 1, padding='same', activation='relu', name=f'{name}_1x1')(h_in)
            b2 = L.Conv2D(c, 3, padding='same', dilation_rate=2, activation='relu', name=f'{name}_d2')(h_in)
            b3 = L.Conv2D(c, 3, padding='same', dilation_rate=3, activation='relu', name=f'{name}_d3')(h_in)
            b = L.Concatenate(name=f'{name}_cat')([b1, b2, b3])  # 8x8x(3c)
            b = L.Conv2D(c, 1, padding='same', name=f'{name}_reduce')(b)
            b = L.Dropout(aspp_drop, name=f'{name}_reduce_do')(b)
            res = L.Conv2D(c, 1, padding='same', name=f'{name}_resproj')(h_in)
            out = L.Add(name=f'{name}_add')([b, res])
            out = L.Activation('relu', name=f'{name}_relu')(out)
            return out

        h = aspp_res(h, c=96, name='LF_aspp')

        # SE reweight
        se = L.GlobalAveragePooling2D(name='LF_gap')(h)
        se = L.Dense(96 // 8, activation='relu', name='LF_se_fc1')(se)
        se = L.Dense(96, activation='sigmoid', name='LF_se_fc2')(se)
        se = L.Reshape((1, 1, 96), name='LF_se_reshape')(se)
        h = L.Multiply(name='LF_se_scale')([h, se])  # 8x8x96

        h = L.SpatialDropout2D(se_spatial_drop, name='LF_spatial_do')(h)

        return h


def HF_ViT_branch(x, name='HF_branch', patch_size=4, token_dim=64, num_blocks=3,
                  token_drop=0.1, attn_drop=0.1, mlp_drop=0.1, head_dim=None, tail_drop=0.05):
    """
    High-frequency branch using patch tokens and dropout.
    """
    H, W = x.shape[1], x.shape[2]
    assert H % patch_size == 0 and W % patch_size == 0, "H and W must be divisible by patch_size"
    gh, gw = H // patch_size, W // patch_size  # 8x8

    with tf.name_scope(name):
        h = L.Conv2D(
            filters=token_dim,
            kernel_size=patch_size,
            strides=patch_size,
            padding='valid',
            activation=None,
            name=f'{name}_patch_embed')(x)                  # [B,8,8,D]
        h = L.Dropout(token_drop, name=f'{name}_patch_do')(h)

        tokens = L.Reshape((gh*gw, token_dim), name=f'{name}_to_seq')(h)
        tokens = PolarPE(H=gh, W=gw, D=token_dim, name=f'{name}_polar_pe')(tokens)

        for i in range(num_blocks):
            tokens = transformer_block(tokens, dim=token_dim, heads=4, mlp=token_dim*2,
                                       attn_drop=attn_drop, mlp_drop=mlp_drop, name=f'{name}_tf{i+1}')

        grid = L.Reshape((gh, gw, token_dim), name=f'{name}_to_grid')(tokens)

        grid = RadialGate(H=gh, W=gw, r_bias=0.55, steep=10.0, name=f'{name}_radial_gate')(grid)
        grid = RingBandpass2D(H=gh, W=gw, r_min=0.5, r_max=1.0, name=f'{name}_ring_bp')(grid)
        grid = L.Dropout(tail_drop, name=f'{name}_tail_do')(grid)

        return grid

class DomainAttention(L.Layer):
    """
    Cross-attention followed by normalized sample-wise sigmoid gates.
    The gate bias initially favors the HF branch slightly.
    """
    def __init__(self, C=96, heads=4, attn_drop=0.1, post_drop=0.0,
                 tau=0.6, lam_ent=0.0, init_bias=0.25, name=None):
        super().__init__(name=name)
        self.C = C
        self.heads = heads
        self.tau = tau
        self.lam_ent = lam_ent
        self.init_bias = init_bias

        self.mha_lf2hf = L.MultiHeadAttention(num_heads=heads, key_dim=C // heads,
                                              dropout=attn_drop, name='DA_mha_lf2hf')
        self.mha_hf2lf = L.MultiHeadAttention(num_heads=heads, key_dim=C // heads,
                                              dropout=attn_drop, name='DA_mha_hf2lf')
        self.norm_lf = L.LayerNormalization(name='DA_norm_lf')
        self.norm_hf = L.LayerNormalization(name='DA_norm_hf')
        self.align_lf = L.Conv2D(C, 1, name='DA_align_lf')
        self.align_hf = L.Conv2D(C, 1, name='DA_align_hf')

        self.gap = L.GlobalAveragePooling2D()
        self.alpha_head = L.Dense(
            2,
            use_bias=True,
            bias_initializer=tf.keras.initializers.Constant(
                [-self.init_bias, self.init_bias]
            ),
            name='DA_alpha_head'
        )
        self.post_do = L.Dropout(post_drop, name='DA_post_do')

    def call(self, inputs, training=False):
        lf, hf = inputs  # [B,8,8,C]
        lf = self.align_lf(lf)
        hf = self.align_hf(hf)

        B = tf.shape(lf)[0]
        N = tf.shape(lf)[1] * tf.shape(lf)[2]

        lf_seq = tf.reshape(lf, [B, N, self.C])
        hf_seq = tf.reshape(hf, [B, N, self.C])
        lf_ctx = self.mha_lf2hf(self.norm_lf(lf_seq), self.norm_hf(hf_seq))
        hf_ctx = self.mha_hf2lf(self.norm_hf(hf_seq), self.norm_lf(lf_seq))
        lf_ctx = tf.reshape(lf_ctx, [B, 8, 8, self.C])
        hf_ctx = tf.reshape(hf_ctx, [B, 8, 8, self.C])

        # Temperature-scaled scalar gates with per-sample normalization.
        s_lf = self.gap(tf.stop_gradient(lf_ctx))   # [B,C]
        s_hf = self.gap(tf.stop_gradient(hf_ctx))   # [B,C]
        stats = tf.concat([s_lf, s_hf], axis=-1)    # [B,2C]

        logits = self.alpha_head(stats) / self.tau  # [B,2]
        g = tf.nn.sigmoid(logits)
        alpha = g / (tf.reduce_sum(g, axis=-1, keepdims=True) + 1e-6)  # [B,2]

        self.last_alpha = alpha  # Expose the original gate for the Fig. 3 diagnostic.
        a_lf = alpha[:, 0:1, None, None]
        a_hf = alpha[:, 1:2, None, None]

        fused = a_lf * lf_ctx + a_hf * hf_ctx
        fused = self.post_do(fused)

        if self.lam_ent > 0.0:
            eps = 1e-6
            ent = -tf.reduce_mean(tf.reduce_sum(alpha * tf.math.log(alpha + eps), axis=-1))
            self.add_loss(self.lam_ent * ent)

        return fused


def Decoder16(x, name='Decoder', drop=0.1):
    """
    Light decoder: 8x8xC -> 16x16x1 with dropout.
    """
    with tf.name_scope(name):
        h = L.Conv2D(128, 3, padding='same', activation='relu', name='Dec_conv1')(x)
        h = L.Dropout(drop, name='Dec_conv1_do')(h)
        h = L.UpSampling2D(size=2, name='Dec_up')(h)  # 16x16
        h = L.Conv2D(64, 3, padding='same', activation='relu', name='Dec_conv2')(h)
        h = L.Dropout(drop, name='Dec_conv2_do')(h)
        y = L.Conv2D(1, 1, padding='same', activation=None, name='Dec_out')(h)
        return y


def create_model_dual(input_shape=(32, 32, 1),
                      lf_conv_drop=0.1, lf_aspp_drop=0.1, lf_se_spatial_drop=0.05,
                      hf_token_drop=0.1, hf_attn_drop=0.1, hf_mlp_drop=0.1, hf_tail_drop=0.05,
                      da_attn_drop=0.1, da_post_drop=0.05,
                      dec_drop=0.1):
    inp_lf = L.Input(input_shape, name='input_lf')
    inp_hf = L.Input(input_shape, name='input_hf')

    lf = LF_CNN_branch(inp_lf, name='LF_branch',
                       conv_drop=lf_conv_drop, aspp_drop=lf_aspp_drop, se_spatial_drop=lf_se_spatial_drop)

    hf = HF_ViT_branch(inp_hf, name='HF_branch', token_dim=64, num_blocks=3,
                       token_drop=hf_token_drop, attn_drop=hf_attn_drop, mlp_drop=hf_mlp_drop,
                       tail_drop=hf_tail_drop)

    fused = DomainAttention(
        C=96,
        attn_drop=da_attn_drop,
        post_drop=da_post_drop,
        tau=0.6,
        lam_ent=0.0,
        init_bias=0.25,
        name='DomainAttention',
    )([lf, hf])

    out = Decoder16(fused, name='Decoder', drop=dec_drop)

    model = M.Model([inp_lf, inp_hf], out, name='MRDM_Simplified_DualIn')
    return model


# ============== Minimal Train Wiring ==============
def compile_model(model, lr=1e-4):
    # Use MAE as requested (no Charbonnier, no extra regularizers)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='mae',
        metrics=['mae']
    )


def build_model(*, compile_for_training=False):
    """Build the experimental model with the archived layer configuration."""
    model = create_model_dual(
        lf_conv_drop=0.15,
        lf_aspp_drop=0.15,
        lf_se_spatial_drop=0.05,
        hf_token_drop=0.0,
        hf_attn_drop=0.0,
        hf_mlp_drop=0.0,
        hf_tail_drop=0.05,
        da_attn_drop=0.05,
        da_post_drop=0.0,
        dec_drop=0.0,
    )
    if compile_for_training:
        compile_model(model, lr=1e-4)
    return model
