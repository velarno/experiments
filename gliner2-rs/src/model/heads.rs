//! Port of the small linear-layer heads in `gliner2/layers.py`:
//! `create_projection_layer`, `create_mlp` (as used for `classifier` /
//! `count_pred` / `CountLSTM.projector`), `extract_elements`, and
//! `SpanMarkerV0`.
//!
//! Inference-only simplification: every `nn.Dropout` in these heads is a
//! no-op in eval mode (multiplies by 1, drops nothing), so it's omitted
//! entirely here — the remaining `Linear`/`ReLU` layout, and therefore the
//! safetensors weight-key layout, is unaffected *except* that
//! `create_projection_layer` always allocates a `Dropout` slot (even at
//! `dropout=0`) while `create_mlp` only does when `dropout > 0`. GLiNER2
//! calls `create_mlp` with `dropout=0.` everywhere it's used at the
//! `Extractor` top level, so the two head shapes end up with different
//! `nn.Sequential` numeric indices — [`ProjectionLayer`] uses `"0"`/`"3"`,
//! [`SimpleMlp`] uses `"0"`/`"2"`. Get this wrong and weight loading fails
//! outright (VarBuilder errors on a missing tensor name), so it's a safe
//! failure mode, not a silent-corruption one.

use candle_core::{DType, Result, Tensor, D};
use candle_nn::{Linear, Module, VarBuilder};

/// `create_projection_layer(hidden_size, dropout, out_dim)`:
/// `Linear(in, out*4) -> ReLU -> [Dropout] -> Linear(out*4, out)`.
pub struct ProjectionLayer {
    fc1: Linear,
    fc2: Linear,
}

impl ProjectionLayer {
    pub fn load(vb: VarBuilder, in_dim: usize, out_dim: usize) -> Result<Self> {
        let inner = out_dim * 4;
        let fc1 = candle_nn::linear(in_dim, inner, vb.pp("0"))?;
        let fc2 = candle_nn::linear(inner, out_dim, vb.pp("3"))?;
        Ok(Self { fc1, fc2 })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.fc2.forward(&self.fc1.forward(x)?.relu()?)
    }
}

/// `create_mlp(input_dim, intermediate_dims, output_dim, dropout=0.,
/// activation="relu", add_layer_norm=False)`: `N` `Linear -> ReLU` pairs
/// (one per `intermediate_dims` entry) followed by a final `Linear`. No
/// Dropout slots since GLiNER2 always calls this with `dropout=0.` at the
/// `Extractor` top level — every other layer index is a bare `ReLU`
/// (no parameters), so weight keys land on even indices: `"0"`, `"2"`, `"4"`, ...
pub struct Mlp {
    layers: Vec<Linear>,
}

impl Mlp {
    pub fn load(
        vb: VarBuilder,
        input_dim: usize,
        intermediate_dims: &[usize],
        output_dim: usize,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(intermediate_dims.len() + 1);
        let mut in_dim = input_dim;
        let mut idx = 0usize;
        for &dim in intermediate_dims {
            layers.push(candle_nn::linear(in_dim, dim, vb.pp(idx.to_string()))?);
            in_dim = dim;
            idx += 2; // slot `idx+1` is the parameterless ReLU
        }
        layers.push(candle_nn::linear(
            in_dim,
            output_dim,
            vb.pp(idx.to_string()),
        )?);
        Ok(Self { layers })
    }

    /// Single hidden layer convenience constructor (`classifier`, `count_pred`,
    /// `CountLSTM.projector`: `intermediate_dims=[hidden_dim]`).
    pub fn load_single_hidden(
        vb: VarBuilder,
        input_dim: usize,
        hidden_dim: usize,
        output_dim: usize,
    ) -> Result<Self> {
        Self::load(vb, input_dim, &[hidden_dim], output_dim)
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let n = self.layers.len();
        let mut h = x.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h)?;
            if i + 1 < n {
                h = h.relu()?;
            }
        }
        Ok(h)
    }
}

/// Port of `extract_elements`: gather rows of `sequence` (B, L, D) at
/// per-batch, per-query positions `indices` (B, N) -> (B, N, D).
pub fn extract_elements(sequence: &Tensor, indices: &Tensor) -> Result<Tensor> {
    let d = sequence.dim(D::Minus1)?;
    let (b, n) = indices.dims2()?;
    let indices = indices.to_dtype(DType::U32)?;
    let expanded = indices
        .unsqueeze(2)?
        .broadcast_as((b, n, d))?
        .contiguous()?;
    sequence.gather(&expanded, 1)
}

/// Port of `SpanMarkerV0` (`span_mode="markerV0"`, the only mode GLiNER2 ships).
pub struct SpanMarkerV0 {
    max_width: usize,
    project_start: ProjectionLayer,
    project_end: ProjectionLayer,
    out_project: ProjectionLayer,
}

impl SpanMarkerV0 {
    pub fn load(vb: VarBuilder, hidden_size: usize, max_width: usize) -> Result<Self> {
        Ok(Self {
            max_width,
            project_start: ProjectionLayer::load(vb.pp("project_start"), hidden_size, hidden_size)?,
            project_end: ProjectionLayer::load(vb.pp("project_end"), hidden_size, hidden_size)?,
            out_project: ProjectionLayer::load(vb.pp("out_project"), hidden_size * 2, hidden_size)?,
        })
    }

    /// `h`: (B, L, D) token representations.
    /// `span_idx`: (B, N, 2) start/end token indices (N = L * max_width, the
    /// dense span grid built by the caller).
    /// Returns (B, L, max_width, D), matching `SpanMarkerV0.forward`.
    pub fn forward(&self, h: &Tensor, span_idx: &Tensor) -> Result<Tensor> {
        let (b, l, d) = h.dims3()?;

        let start_rep = self.project_start.forward(h)?;
        let end_rep = self.project_end.forward(h)?;

        let start_idx = span_idx.narrow(2, 0, 1)?.squeeze(2)?;
        let end_idx = span_idx.narrow(2, 1, 1)?.squeeze(2)?;

        let start_span_rep = extract_elements(&start_rep, &start_idx)?;
        let end_span_rep = extract_elements(&end_rep, &end_idx)?;

        let cat = Tensor::cat(&[&start_span_rep, &end_span_rep], 2)?.relu()?;
        let out = self.out_project.forward(&cat)?;
        out.reshape((b, l, self.max_width, d))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use candle_nn::VarMap;

    #[test]
    fn span_marker_v0_shapes() {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);

        let hidden = 8usize;
        let max_width = 3usize;
        let marker = SpanMarkerV0::load(vb, hidden, max_width).unwrap();

        let batch = 2usize;
        let seq_len = 5usize;
        let h = Tensor::randn(0f32, 1f32, (batch, seq_len, hidden), &device).unwrap();

        // dense span grid: every (start, start+w) pair for w in [0, max_width)
        let mut idx = Vec::new();
        for _b in 0..batch {
            for start in 0..seq_len {
                for w in 0..max_width {
                    let end = (start + w).min(seq_len - 1);
                    idx.push(start as u32);
                    idx.push(end as u32);
                }
            }
        }
        let n = seq_len * max_width;
        let span_idx = Tensor::from_vec(idx, (batch, n, 2), &device).unwrap();

        let out = marker.forward(&h, &span_idx).unwrap();
        assert_eq!(out.dims(), &[batch, seq_len, max_width, hidden]);
    }

    #[test]
    fn mlp_and_projection_layer_shapes() {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);

        let hidden = 8usize;
        let mlp = Mlp::load_single_hidden(vb.pp("mlp"), hidden, hidden * 2, 1).unwrap();
        let x = Tensor::randn(0f32, 1f32, (4usize, hidden), &device).unwrap();
        let y = mlp.forward(&x).unwrap();
        assert_eq!(y.dims(), &[4, 1]);

        let deep_mlp = Mlp::load(vb.pp("deep"), hidden, &[hidden, hidden], hidden).unwrap();
        let y2 = deep_mlp.forward(&x).unwrap();
        assert_eq!(y2.dims(), &[4, hidden]);

        let proj = ProjectionLayer::load(vb.pp("proj"), hidden, hidden).unwrap();
        let z = proj.forward(&x).unwrap();
        assert_eq!(z.dims(), &[4, hidden]);
    }
}
