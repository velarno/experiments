//! Port of the count-conditioned embedding modules in `gliner2/layers.py`:
//! `CompileSafeGRU`, `CountLSTM` (default `counting_layer`), `CountLSTMv2`
//! (+ `DownscaledTransformer`), and `CountLSTMoE`. Which one a checkpoint
//! uses is selected by `ExtractorConfig.counting_layer` and dispatched via
//! [`CountEmbed`].
//!
//! Inference-only simplification: every `nn.Dropout` here is a no-op in eval
//! mode and is omitted (see `heads.rs` doc comment for why this is safe and
//! how it does/doesn't shift weight-key indices per module).

use candle_core::{Result, Tensor, D};
use candle_nn::{Embedding, LayerNorm, Linear, Module, VarBuilder};

use super::heads::Mlp;

// =============================================================================
// CompileSafeGRU
// =============================================================================

/// Port of `CompileSafeGRU` — a single-layer GRU cell loop using the same
/// parameter names as `nn.GRU` (`weight_ih_l0`, `weight_hh_l0`, `bias_ih_l0`,
/// `bias_hh_l0`) so checkpoints saved with `nn.GRU` load unchanged.
pub struct CompileSafeGru {
    weight_ih: Tensor, // (3*hidden, input)
    weight_hh: Tensor, // (3*hidden, hidden)
    bias_ih: Tensor,   // (3*hidden,)
    bias_hh: Tensor,   // (3*hidden,)
    hidden_size: usize,
}

impl CompileSafeGru {
    pub fn load(vb: VarBuilder, input_size: usize, hidden_size: usize) -> Result<Self> {
        let weight_ih = vb.get((3 * hidden_size, input_size), "weight_ih_l0")?;
        let weight_hh = vb.get((3 * hidden_size, hidden_size), "weight_hh_l0")?;
        let bias_ih = vb.get(3 * hidden_size, "bias_ih_l0")?;
        let bias_hh = vb.get(3 * hidden_size, "bias_hh_l0")?;
        Ok(Self {
            weight_ih,
            weight_hh,
            bias_ih,
            bias_hh,
            hidden_size,
        })
    }

    /// `x`: (seq_len, batch, input_size); `h0`: (batch, hidden_size).
    /// Returns (seq_len, batch, hidden_size) — hidden state at each step.
    pub fn forward(&self, x: &Tensor, h0: &Tensor) -> Result<Tensor> {
        let seq_len = x.dim(0)?;
        let batch = h0.dim(0)?;
        if seq_len == 0 {
            return Tensor::zeros((0, batch, self.hidden_size), x.dtype(), x.device());
        }

        let wih_t = self.weight_ih.t()?;
        let whh_t = self.weight_hh.t()?;
        let h_size = self.hidden_size;

        let mut h = h0.clone();
        let mut outputs = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let xt = x.narrow(0, t, 1)?.squeeze(0)?; // (batch, input)
            let gi = xt.matmul(&wih_t)?.broadcast_add(&self.bias_ih)?; // (batch, 3H)
            let gh = h.matmul(&whh_t)?.broadcast_add(&self.bias_hh)?; // (batch, 3H)

            let i_r = gi.narrow(1, 0, h_size)?;
            let i_z = gi.narrow(1, h_size, h_size)?;
            let i_n = gi.narrow(1, 2 * h_size, h_size)?;
            let h_r = gh.narrow(1, 0, h_size)?;
            let h_z = gh.narrow(1, h_size, h_size)?;
            let h_n = gh.narrow(1, 2 * h_size, h_size)?;

            let r = candle_nn::ops::sigmoid(&(i_r + h_r)?)?;
            let z = candle_nn::ops::sigmoid(&(i_z + h_z)?)?;
            let n = (i_n + r.mul(&h_n)?)?.tanh()?;

            // h = (1 - z) * n + z * h
            let one_minus_z = z.affine(-1.0, 1.0)?;
            h = (one_minus_z.mul(&n)? + z.mul(&h)?)?;
            outputs.push(h.clone());
        }

        Tensor::stack(&outputs, 0)
    }
}

// =============================================================================
// CountLSTM (default `counting_layer`)
// =============================================================================

/// Port of `CountLSTM`.
pub struct CountLstm {
    pos_embedding: Embedding,
    gru: CompileSafeGru,
    projector: Mlp,
    max_count: usize,
}

impl CountLstm {
    pub fn load(vb: VarBuilder, hidden_size: usize, max_count: usize) -> Result<Self> {
        let pos_embedding = candle_nn::embedding(max_count, hidden_size, vb.pp("pos_embedding"))?;
        let gru = CompileSafeGru::load(vb.pp("gru"), hidden_size, hidden_size)?;
        let projector = Mlp::load_single_hidden(
            vb.pp("projector"),
            hidden_size * 2,
            hidden_size * 4,
            hidden_size,
        )?;
        Ok(Self {
            pos_embedding,
            gru,
            projector,
            max_count,
        })
    }

    /// `pc_emb`: (M, D) field embeddings. Returns (L, M, D), `L = min(gold_count, max_count)`.
    pub fn forward(&self, pc_emb: &Tensor, gold_count: usize) -> Result<Tensor> {
        let (m, d) = pc_emb.dims2()?;
        let l = gold_count.min(self.max_count);
        if l == 0 {
            // Never hit by engine.rs (callers skip count_embed when
            // pred_count <= 0), but zero-sized tensors trip up candle's
            // Linear reshape-with-inferred-hole path, so short-circuit.
            return Tensor::zeros((0, m, d), pc_emb.dtype(), pc_emb.device());
        }

        let idx: Vec<u32> = (0..l as u32).collect();
        let idx_t = Tensor::from_vec(idx, l, pc_emb.device())?;
        let pos = self.pos_embedding.forward(&idx_t)?; // (L, D)
        let pos_seq = pos.unsqueeze(1)?.broadcast_as((l, m, d))?.contiguous()?;

        let output = self.gru.forward(&pos_seq, pc_emb)?; // (L, M, D)
        let pc_broadcast = pc_emb.unsqueeze(0)?.broadcast_as((l, m, d))?.contiguous()?;
        let cat = Tensor::cat(&[&output, &pc_broadcast], 2)?; // (L, M, 2D)
        self.projector.forward(&cat)
    }
}

// =============================================================================
// DownscaledTransformer (used by CountLSTMv2)
// =============================================================================

/// Port of `nn.MultiheadAttention` (as used inside `nn.TransformerEncoderLayer`,
/// `batch_first=True`): combined `in_proj_weight`/`in_proj_bias`, split into
/// q/k/v, standard scaled dot-product multi-head attention, no mask.
struct MultiHeadSelfAttention {
    in_proj_weight: Tensor, // (3*embed, embed)
    in_proj_bias: Tensor,   // (3*embed,)
    out_proj: Linear,
    num_heads: usize,
}

impl MultiHeadSelfAttention {
    fn load(vb: VarBuilder, embed_dim: usize, num_heads: usize) -> Result<Self> {
        let in_proj_weight = vb.get((3 * embed_dim, embed_dim), "in_proj_weight")?;
        let in_proj_bias = vb.get(3 * embed_dim, "in_proj_bias")?;
        let out_proj = candle_nn::linear(embed_dim, embed_dim, vb.pp("out_proj"))?;
        Ok(Self {
            in_proj_weight,
            in_proj_bias,
            out_proj,
            num_heads,
        })
    }

    /// `x`: (batch, seq, embed_dim).
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, s, e) = x.dims3()?;
        let head_dim = e / self.num_heads;

        let x2 = x.reshape((b * s, e))?;
        let qkv = x2
            .matmul(&self.in_proj_weight.t()?)?
            .broadcast_add(&self.in_proj_bias)?; // (b*s, 3e)
        let qkv = qkv.reshape((b, s, 3 * e))?;

        let q = qkv.narrow(2, 0, e)?;
        let k = qkv.narrow(2, e, e)?;
        let v = qkv.narrow(2, 2 * e, e)?;

        let to_heads = |t: &Tensor| -> Result<Tensor> {
            t.reshape((b, s, self.num_heads, head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let q = to_heads(&q)?; // (b, heads, s, head_dim)
        let k = to_heads(&k)?;
        let v = to_heads(&v)?;

        let scale = (head_dim as f64).sqrt();
        let scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? / scale)?; // (b, heads, s, s)
        let probs = candle_nn::ops::softmax(&scores, D::Minus1)?;
        let ctx = probs.matmul(&v)?; // (b, heads, s, head_dim)
        let ctx = ctx.transpose(1, 2)?.contiguous()?.reshape((b, s, e))?;

        self.out_proj.forward(&ctx)
    }
}

/// Port of `nn.TransformerEncoderLayer` (post-LN, ReLU activation — PyTorch
/// defaults, unoverridden by GLiNER2), Dropout omitted (eval no-op).
struct TransformerEncoderLayer {
    self_attn: MultiHeadSelfAttention,
    linear1: Linear,
    linear2: Linear,
    norm1: LayerNorm,
    norm2: LayerNorm,
}

impl TransformerEncoderLayer {
    fn load(
        vb: VarBuilder,
        hidden_size: usize,
        num_heads: usize,
        dim_feedforward: usize,
    ) -> Result<Self> {
        const LAYER_NORM_EPS: f64 = 1e-5; // torch.nn.TransformerEncoderLayer default
        Ok(Self {
            self_attn: MultiHeadSelfAttention::load(vb.pp("self_attn"), hidden_size, num_heads)?,
            linear1: candle_nn::linear(hidden_size, dim_feedforward, vb.pp("linear1"))?,
            linear2: candle_nn::linear(dim_feedforward, hidden_size, vb.pp("linear2"))?,
            norm1: candle_nn::layer_norm(hidden_size, LAYER_NORM_EPS, vb.pp("norm1"))?,
            norm2: candle_nn::layer_norm(hidden_size, LAYER_NORM_EPS, vb.pp("norm2"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let sa = self.self_attn.forward(x)?;
        let x = self.norm1.forward(&(x + sa)?)?;
        let ff = self.linear2.forward(&self.linear1.forward(&x)?.relu()?)?;
        self.norm2.forward(&(&x + ff)?)
    }
}

/// Port of `DownscaledTransformer`. Self-attention runs over the `M` (field)
/// dimension, `L` (count steps) is the batch dimension — matches
/// `batch_first=True` applied to a `(L, M, hidden)` tensor.
pub struct DownscaledTransformer {
    in_projector: Linear,
    layers: Vec<TransformerEncoderLayer>,
    out_projector: Mlp,
}

impl DownscaledTransformer {
    pub fn load(
        vb: VarBuilder,
        input_size: usize,
        hidden_size: usize,
        num_heads: usize,
        num_layers: usize,
    ) -> Result<Self> {
        let in_projector = candle_nn::linear(input_size, hidden_size, vb.pp("in_projector"))?;
        let mut layers = Vec::with_capacity(num_layers);
        let vb_layers = vb.pp("transformer").pp("layers");
        for i in 0..num_layers {
            layers.push(TransformerEncoderLayer::load(
                vb_layers.pp(i.to_string()),
                hidden_size,
                num_heads,
                hidden_size * 2,
            )?);
        }
        let out_projector = Mlp::load(
            vb.pp("out_projector"),
            hidden_size + input_size,
            &[input_size, input_size],
            input_size,
        )?;
        Ok(Self {
            in_projector,
            layers,
            out_projector,
        })
    }

    /// `x`: (L, M, input_size) -> (L, M, input_size).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let original_x = x;
        let mut h = self.in_projector.forward(x)?;
        for layer in &self.layers {
            h = layer.forward(&h)?;
        }
        let cat = Tensor::cat(&[&h, original_x], 2)?;
        self.out_projector.forward(&cat)
    }
}

// =============================================================================
// CountLSTMv2
// =============================================================================

pub struct CountLstmV2 {
    pos_embedding: Embedding,
    gru: CompileSafeGru,
    transformer: DownscaledTransformer,
    max_count: usize,
}

impl CountLstmV2 {
    pub fn load(vb: VarBuilder, hidden_size: usize, max_count: usize) -> Result<Self> {
        let pos_embedding = candle_nn::embedding(max_count, hidden_size, vb.pp("pos_embedding"))?;
        let gru = CompileSafeGru::load(vb.pp("gru"), hidden_size, hidden_size)?;
        let transformer =
            DownscaledTransformer::load(vb.pp("transformer"), hidden_size, 128, 4, 2)?;
        Ok(Self {
            pos_embedding,
            gru,
            transformer,
            max_count,
        })
    }

    pub fn forward(&self, pc_emb: &Tensor, gold_count: usize) -> Result<Tensor> {
        let (m, d) = pc_emb.dims2()?;
        let l = gold_count.min(self.max_count);
        if l == 0 {
            return Tensor::zeros((0, m, d), pc_emb.dtype(), pc_emb.device());
        }

        let idx: Vec<u32> = (0..l as u32).collect();
        let idx_t = Tensor::from_vec(idx, l, pc_emb.device())?;
        let pos = self.pos_embedding.forward(&idx_t)?;
        let pos_seq = pos.unsqueeze(1)?.broadcast_as((l, m, d))?.contiguous()?;

        let output = self.gru.forward(&pos_seq, pc_emb)?; // (L, M, D)
        let pc_broadcast = pc_emb.unsqueeze(0)?.broadcast_as((l, m, d))?.contiguous()?;
        let summed = (output + pc_broadcast)?;
        self.transformer.forward(&summed)
    }
}

// =============================================================================
// CountLSTMoE
// =============================================================================

pub struct CountLstmoe {
    pos_embedding: Embedding,
    gru: CompileSafeGru,
    w1: Tensor, // (E, D, inner)
    b1: Tensor, // (E, inner)
    w2: Tensor, // (E, inner, D)
    b2: Tensor, // (E, D)
    router_fc1: Linear,
    router_fc2: Linear,
    n_experts: usize,
    max_count: usize,
}

impl CountLstmoe {
    pub fn load(
        vb: VarBuilder,
        hidden_size: usize,
        max_count: usize,
        n_experts: usize,
        ffn_mult: usize,
    ) -> Result<Self> {
        let inner = hidden_size * ffn_mult;
        Ok(Self {
            pos_embedding: candle_nn::embedding(max_count, hidden_size, vb.pp("pos_embedding"))?,
            gru: CompileSafeGru::load(vb.pp("gru"), hidden_size, hidden_size)?,
            w1: vb.get((n_experts, hidden_size, inner), "w1")?,
            b1: vb.get((n_experts, inner), "b1")?,
            w2: vb.get((n_experts, inner, hidden_size), "w2")?,
            b2: vb.get((n_experts, hidden_size), "b2")?,
            router_fc1: candle_nn::linear(hidden_size, hidden_size, vb.pp("router").pp("0"))?,
            router_fc2: candle_nn::linear(hidden_size, n_experts, vb.pp("router").pp("2"))?,
            n_experts,
            max_count,
        })
    }

    /// `pc_emb`: (M, D). Returns (L, M, D).
    pub fn forward(&self, pc_emb: &Tensor, gold_count: usize) -> Result<Tensor> {
        let (m, d) = pc_emb.dims2()?;
        let l = gold_count.min(self.max_count);
        if l == 0 {
            return Tensor::zeros((0, m, d), pc_emb.dtype(), pc_emb.device());
        }

        let idx: Vec<u32> = (0..l as u32).collect();
        let idx_t = Tensor::from_vec(idx, l, pc_emb.device())?;
        let pos = self.pos_embedding.forward(&idx_t)?;
        let pos_seq = pos.unsqueeze(1)?.broadcast_as((l, m, d))?.contiguous()?;

        let h = self.gru.forward(&pos_seq, pc_emb)?; // (L, M, D)

        // router(h): Linear -> GELU(exact) -> Linear -> Softmax
        let gates = self.router_fc1.forward(&h)?.gelu_erf()?;
        let gates = self.router_fc2.forward(&gates)?; // (L, M, E)
        let gates = candle_nn::ops::softmax(&gates, D::Minus1)?;

        let h_flat = h.reshape((l * m, d))?;
        let mut expert_outs = Vec::with_capacity(self.n_experts);
        for e in 0..self.n_experts {
            let w1e = self.w1.get(e)?; // (D, inner)
            let b1e = self.b1.get(e)?; // (inner)
            let x = h_flat.matmul(&w1e)?.broadcast_add(&b1e)?.gelu_erf()?; // (L*M, inner)

            let w2e = self.w2.get(e)?; // (inner, D)
            let b2e = self.b2.get(e)?; // (D)
            let out_e = x.matmul(&w2e)?.broadcast_add(&b2e)?; // (L*M, D)
            expert_outs.push(out_e);
        }
        let expert_stack = Tensor::stack(&expert_outs, 1)?.reshape((l, m, self.n_experts, d))?; // (L,M,E,D)

        let weighted = gates.unsqueeze(D::Minus1)?.broadcast_mul(&expert_stack)?; // (L,M,E,D)
        weighted.sum(2) // (L,M,D)
    }
}

// =============================================================================
// Dispatch
// =============================================================================

pub enum CountEmbed {
    Lstm(CountLstm),
    LstmV2(CountLstmV2),
    LstmMoe(CountLstmoe),
}

impl CountEmbed {
    pub fn load(vb: VarBuilder, counting_layer: &str, hidden_size: usize) -> Result<Self> {
        const MAX_COUNT: usize = 20;
        match counting_layer {
            "count_lstm" => Ok(CountEmbed::Lstm(CountLstm::load(vb, hidden_size, MAX_COUNT)?)),
            "count_lstm_v2" => Ok(CountEmbed::LstmV2(CountLstmV2::load(vb, hidden_size, MAX_COUNT)?)),
            "count_lstm_moe" => Ok(CountEmbed::LstmMoe(CountLstmoe::load(vb, hidden_size, MAX_COUNT, 4, 2)?)),
            other => Err(candle_core::Error::Msg(format!(
                "unknown counting_layer {other:?} (expected count_lstm, count_lstm_v2, or count_lstm_moe)"
            ))
            .bt()),
        }
    }

    pub fn forward(&self, pc_emb: &Tensor, gold_count: usize) -> Result<Tensor> {
        match self {
            CountEmbed::Lstm(m) => m.forward(pc_emb, gold_count),
            CountEmbed::LstmV2(m) => m.forward(pc_emb, gold_count),
            CountEmbed::LstmMoe(m) => m.forward(pc_emb, gold_count),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::VarMap;

    #[test]
    fn compile_safe_gru_shapes_and_zero_length() {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let gru = CompileSafeGru::load(vb, 4, 4).unwrap();
        let device = Device::Cpu;
        let h0 = Tensor::randn(0f32, 1f32, (3usize, 4usize), &device).unwrap();
        let x = Tensor::randn(0f32, 1f32, (5usize, 3usize, 4usize), &device).unwrap();
        let out = gru.forward(&x, &h0).unwrap();
        assert_eq!(out.dims(), &[5, 3, 4]);

        let x0 = Tensor::zeros((0usize, 3usize, 4usize), DType::F32, &device).unwrap();
        let out0 = gru.forward(&x0, &h0).unwrap();
        assert_eq!(out0.dims(), &[0, 3, 4]);
    }

    #[test]
    fn count_lstm_shapes() {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let hidden = 6usize;
        let m = CountLstm::load(vb, hidden, 20).unwrap();
        let pc_emb = Tensor::randn(0f32, 1f32, (3usize, hidden), &Device::Cpu).unwrap();
        let out = m.forward(&pc_emb, 5).unwrap();
        assert_eq!(out.dims(), &[5, 3, hidden]);

        // gold_count above max_count is clamped
        let out2 = m.forward(&pc_emb, 999).unwrap();
        assert_eq!(out2.dims(), &[20, 3, hidden]);

        let out3 = m.forward(&pc_emb, 0).unwrap();
        assert_eq!(out3.dims(), &[0, 3, hidden]);
    }

    #[test]
    fn downscaled_transformer_shapes() {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let hidden = 8usize;
        let t = DownscaledTransformer::load(vb, hidden, 16, 4, 2).unwrap();
        let x = Tensor::randn(0f32, 1f32, (3usize, 5usize, hidden), &Device::Cpu).unwrap();
        let out = t.forward(&x).unwrap();
        assert_eq!(out.dims(), &[3, 5, hidden]);
    }

    #[test]
    fn count_lstm_v2_shapes() {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let hidden = 8usize;
        let m = CountLstmV2::load(vb, hidden, 20).unwrap();
        let pc_emb = Tensor::randn(0f32, 1f32, (3usize, hidden), &Device::Cpu).unwrap();
        let out = m.forward(&pc_emb, 4).unwrap();
        assert_eq!(out.dims(), &[4, 3, hidden]);
    }

    #[test]
    fn count_lstm_moe_shapes() {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let hidden = 6usize;
        let m = CountLstmoe::load(vb, hidden, 20, 4, 2).unwrap();
        let pc_emb = Tensor::randn(0f32, 1f32, (3usize, hidden), &Device::Cpu).unwrap();
        let out = m.forward(&pc_emb, 4).unwrap();
        assert_eq!(out.dims(), &[4, 3, hidden]);
    }
}
