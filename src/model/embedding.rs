#[cfg(test)]
use crate::gguf::MappedWeights;
#[cfg(test)]
use crate::quant::RowKernel;
use std::io;

pub const WIDTH: usize = 2048;
pub const STREAMS: usize = 4;
pub const STREAM_WIDTH: usize = WIDTH * STREAMS;
pub const VOCAB: usize = 248_320;

#[cfg(test)]
pub(crate) struct Rows<'a> {
    bytes: &'a [u8],
    kernel: RowKernel,
    count: usize,
}

#[cfg(test)]
impl<'a> Rows<'a> {
    pub(crate) fn load(
        weights: &'a MappedWeights<'_>,
        name: &str,
        width: usize,
        count: usize,
    ) -> io::Result<Self> {
        let (tensor, bytes) = weights
            .get(name)
            .ok_or_else(|| invalid(format!("missing tensor {name}")))?;
        if tensor.dimensions != [width as u64, count as u64] {
            return Err(invalid(format!("invalid row shape for {name}")));
        }
        let kernel = RowKernel::new(tensor.kind, width)?;
        if kernel.row_bytes().checked_mul(count) != Some(bytes.len()) {
            return Err(invalid(format!("invalid stored byte length for {name}")));
        }
        Ok(Self {
            bytes,
            kernel,
            count,
        })
    }

    pub(crate) fn project(
        &self,
        input: &[f32],
        output: &mut [f32],
        scratch: &mut [u32],
    ) -> io::Result<()> {
        if output.len() != self.count {
            return Err(invalid(
                "projection output row count does not match its weight",
            ));
        }
        let encoded = self.kernel.encode(input, scratch)?;
        for (row, value) in self.bytes.chunks_exact(self.kernel.row_bytes()).zip(output) {
            *value = self.kernel.dot(row, &encoded)?;
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) fn rms_scale(stream: &[f32]) -> f32 {
    let squares = stream.iter().map(|&x| f64::from(x * x)).sum::<f64>();
    let mean = (squares / stream.len() as f64) as f32;
    1.0 / (mean + 1.0e-6).sqrt()
}

#[cfg(test)]
pub(crate) fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

pub(crate) fn invalid(detail: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, detail.into())
}
