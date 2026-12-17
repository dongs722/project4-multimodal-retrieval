import math
import numpy as np


class LayerNorm:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        """Provided: Normalize each token's features; input/output [B,L,D]."""
        mean = x.mean(axis=-1, keepdims=True)
        centered = x - mean
        variance = (centered * centered).mean(axis=-1, keepdims=True)
        normalized = centered / np.sqrt(variance + 1e-5)
        return normalized * self.weight + self.bias


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # [3D]
        self.out_weight = weights[prefix + '.out_proj.weight'] # [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads                  # 64

    def split_heads(self, x):
        """TODO-02: Split D features into H heads; D=768,H=12 or D=512,H=8."""
        # Step 1: [B,L,D] -> [B,L,H,64]
        x = x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim)
        # Step 2: [B,L,H,64] -> [B,H,L,64]
        x = x.transpose(0, 2, 1, 3)
        return x

    def __call__(self, x, causal=False):
        """TODO-03: Compute H-head attention; input/output [B,L,D]."""
        B, L, D = x.shape

        # Step 1: [B,L,D] -> [B,L,3D]
        qkv = x @ self.qkv_weight.T + self.qkv_bias

        # Step 2: slice Q, K, V
        q, k, v = np.split(qkv, 3, axis=-1)

        # Step 3: split heads (provided)
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        # Step 4: [B,H,L,64] -> [B,H,64,L]
        k_t = k.transpose(0, 1, 3, 2)

        # Step 5: [B,H,L,L]
        scores = q @ k_t / math.sqrt(self.head_dim)

        # Step 7: causal mask (provided)
        if causal:
            for query in range(x.shape[1]):
                scores[:, :, query, query + 1:] = -1e9

        # Step 8: subtract row max
        scores = scores - scores.max(axis=-1, keepdims=True)

        # Step 9: exp
        weights = np.exp(scores)

        # Step 10: normalize
        weights = weights / weights.sum(axis=-1, keepdims=True)

        # Step 11: weight values
        out = weights @ v

        # Step 12: [B,H,L,64] -> [B,L,H,64]
        out = out.transpose(0, 2, 1, 3)

        # Step 13: join heads
        out = out.reshape(B, L, D)

        # Step 14: output projection
        out = out @ self.out_weight.T + self.out_bias
        return out


class GELU:
    def __call__(self, x):
        """Provided: Exact OpenCLIP GELU."""
        values = x.reshape(-1)
        activated = []
        divisor = math.sqrt(2.0)
        for value in values:
            activated.append(math.erf(float(value) / divisor))
        erf_values = np.array(activated, dtype='float32').reshape(x.shape)
        return 0.5 * x * (1.0 + erf_values)


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'], weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'], weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights, prefix+'.attn', heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        """TODO-04: Connect attention, MLP and residual paths; [B,L,D]."""
        # Step 1
        h = self.norm1(x)
        # Step 2
        h = self.attention(h, causal=causal)
        # Step 3
        x = x + h
        # Step 4
        h = self.norm2(x)
        # Step 5
        h = h @ self.fc1_weight.T + self.fc1_bias
        # Step 6
        h = self.gelu(h)
        # Step 7
        h = h @ self.fc2_weight.T + self.fc2_bias
        # Step 8
        x = x + h
        return x


class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072)
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = []
        for layer in range(12):
            prefix = 'visual.transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 12))
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']

    def patchify(self, images):
        """TODO-01: [B,3,224,224] -> [B,49,3072]."""
        B = images.shape[0]
        x = images.reshape(B, 3, 7, 32, 7, 32)
        x = x.transpose(0, 2, 4, 1, 3, 5)
        x = x.reshape(B, 49, 3072)
        return x

    def embed(self, images):
        """TODO-05: [B,3,224,224] -> [B,50,768]."""
        patches = self.patchify(images)

        # Step 2: [B,49,3072] @ [3072,768] -> [B,49,768]
        tokens = patches @ self.patch_weight.T

        # Step 3: CLS (provided)
        cls = np.tile(self.cls, (images.shape[0], 1, 1))

        # Step 4: [B,1,768] + [B,49,768] -> [B,50,768]
        tokens = np.concatenate([cls, tokens], axis=1)

        # Step 5: add position
        tokens = tokens + self.position
        return tokens

    def __call__(self, images):
        """TODO-06: [B,3,224,224] -> [B,512]."""
        x = self.embed(images)

        # Step 2: pre-norm
        x = self.pre_norm(x)

        # Step 3: 12 blocks, no causal
        for block in self.blocks:
            x = block(x, causal=False)

        # Step 4: CLS token
        x = x[:, 0, :]

        # Step 5: post-norm + projection
        x = self.post_norm(x)
        x = x @ self.projection

        # Step 6: norm
        lengths = np.sqrt((x * x).sum(axis=-1, keepdims=True))

        # Step 7: clamp
        lengths = np.maximum(lengths, 1e-12)

        # Step 8: unit length
        x = x / lengths
        return x