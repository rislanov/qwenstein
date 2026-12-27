use crate::gguf::GgmlType;
use std::{ffi::c_void, io, mem, slice, sync::OnceLock};

type DecodeFn = unsafe extern "C" fn(*const c_void, *mut f32, i64);
type EncodeFn = unsafe extern "C" fn(*const f32, *mut c_void, i64);
type DotFn =
    unsafe extern "C" fn(i32, *mut f32, usize, *const c_void, usize, *const c_void, usize, i32);

#[derive(Default)]
#[repr(C)]
struct NativeKernel {
    row_bytes: usize,
    activation_bytes: usize,
    activation_type: i32,
    decode: Option<DecodeFn>,
    encode: Option<EncodeFn>,
    dot: Option<DotFn>,
}

unsafe extern "C" {
    fn qwenstein_ggml_init() -> i32;
    fn qwenstein_ggml_row_kernel(kind: i32, count: i32, out: *mut NativeKernel) -> i32;
    #[cfg(test)]
    fn qwenstein_ggml_silu(count: i32, values: *mut f32);
    fn qwenstein_ggml_swiglu(count: i32, values: *mut f32, gate: *const f32);
    #[cfg(test)]
    fn qwenstein_ggml_softmax(count: i32, values: *mut f32);
    #[cfg(test)]
    fn qwenstein_ggml_dot_f32_128(left: *const f32, right: *const f32) -> f32;
    #[cfg(test)]
    fn qwenstein_ggml_dot_f16_f32_256(left: *const u16, right: *const f32) -> f32;
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct CpuOps(());

#[cfg(test)]
impl CpuOps {
    pub(crate) fn new() -> io::Result<Self> {
        initialize()?;
        Ok(Self(()))
    }

    pub(crate) fn dot_f32(&self, left: &[f32; 128], right: &[f32; 128]) -> f32 {
        // SAFETY: fixed-size arrays supply the exact GGML row width, and new checked CPU support.
        unsafe { qwenstein_ggml_dot_f32_128(left.as_ptr(), right.as_ptr()) }
    }

    pub(crate) fn dot_f16_f32(&self, left: &[u16; 256], right: &[f32; 256]) -> f32 {
        // SAFETY: fixed-size arrays supply the exact GGML row width, and new checked CPU support.
        unsafe { qwenstein_ggml_dot_f16_f32_256(left.as_ptr(), right.as_ptr()) }
    }

    pub(crate) fn silu_in_place(&self, values: &mut [f32; 8192]) {
        // SAFETY: values supplies the fixed row width, and new checked CPU support.
        unsafe { qwenstein_ggml_silu(8192, values.as_mut_ptr()) }
    }
}

fn initialize() -> io::Result<()> {
    static INITIALIZED: OnceLock<bool> = OnceLock::new();
    let ready = INITIALIZED.get_or_init(|| {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            // SAFETY: CPU instruction set support was checked above.
            && unsafe { qwenstein_ggml_init() == 1 }
    });
    if !ready {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "GGML AVX2, FMA, F16C and BMI support required",
        ));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn silu_in_place(values: &mut [f32]) -> io::Result<()> {
    let count = i32::try_from(values.len()).map_err(|_| invalid("vector exceeds GGML limits"))?;
    initialize()?;
    // SAFETY: values is writable for count elements, and the CPU feature gate passed.
    unsafe { qwenstein_ggml_silu(count, values.as_mut_ptr()) };
    Ok(())
}

pub(crate) fn swiglu_in_place(values: &mut [f32], gate: &[f32]) -> io::Result<()> {
    if values.len() != gate.len() {
        return Err(invalid("SwiGLU inputs have different lengths"));
    }
    let count = i32::try_from(values.len()).map_err(|_| invalid("vector exceeds GGML limits"))?;
    initialize()?;
    // SAFETY: both slices contain count elements and Rust guarantees they are disjoint.
    unsafe { qwenstein_ggml_swiglu(count, values.as_mut_ptr(), gate.as_ptr()) };
    Ok(())
}

#[cfg(test)]
pub(crate) fn softmax_in_place(values: &mut [f32]) -> io::Result<()> {
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return Err(invalid("softmax requires finite, nonempty logits"));
    }
    let count = i32::try_from(values.len()).map_err(|_| invalid("vector exceeds GGML limits"))?;
    initialize()?;
    // SAFETY: values is nonempty and writable for count elements; the CPU feature gate passed.
    unsafe { qwenstein_ggml_softmax(count, values.as_mut_ptr()) };
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum ActivationType {
    F32 = 0,
    Q8_0 = 8,
    Q8K = 15,
    Bf16 = 30,
}

impl ActivationType {
    fn from_weight(kind: GgmlType) -> Self {
        use GgmlType::*;
        match kind {
            F32 | F16 => Self::F32,
            Q8_0 | Iq4Nl => Self::Q8_0,
            Q4K | Q5K | Q6K | Iq4Xs => Self::Q8K,
            Bf16 => Self::Bf16,
        }
    }

    const fn block_layout(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::Bf16 => (1, 2),
            Self::Q8_0 => (32, 34),
            Self::Q8K => (256, 292),
        }
    }

    fn validate(self, input: &[f32]) -> io::Result<()> {
        if input.iter().any(|value| !value.is_finite()) {
            return Err(invalid("activation contains a non-finite value"));
        }
        match self {
            Self::Bf16 if input.iter().any(|v| v.abs() > f32::from_bits(0x7f7f_0000)) => {
                return Err(invalid("activation exceeds finite BF16 range"));
            }
            Self::Q8_0 | Self::Q8K => {
                let (block, _) = self.block_layout();
                for values in input.chunks_exact(block) {
                    let max = values.iter().map(|value| value.abs()).fold(0.0, f32::max);
                    if max != 0.0 && !(127.0 / max).is_finite() {
                        return Err(invalid("activation block reciprocal scale overflows FP32"));
                    }
                    if self == Self::Q8_0 && max > 65_504.0 * 127.0 {
                        return Err(invalid("activation block scale exceeds finite FP16 range"));
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// A checked GGML row operator for one fixed weight format and width.
pub struct RowKernel {
    kind: GgmlType,
    count: i32,
    row_bytes: usize,
    activation_bytes: usize,
    activation_type: ActivationType,
    decode: DecodeFn,
    encode: EncodeFn,
    dot: DotFn,
}

/// Activation bytes borrowed from the original F32 input or caller-owned scratch.
/// Kernels with the same activation format and width can reuse this encoding.
pub struct Activation<'a> {
    kind: ActivationType,
    count: i32,
    bytes: &'a [u8],
}

impl Activation<'_> {
    pub fn kind(&self) -> ActivationType {
        self.kind
    }

    pub fn as_bytes(&self) -> &[u8] {
        self.bytes
    }
}

#[cfg(feature = "runtime")]
impl<'a> Activation<'a> {
    pub(crate) fn from_routed_q8k(count: usize, bytes: &'a [u8]) -> io::Result<Self> {
        let kind = ActivationType::Q8K;
        let (block, size) = kind.block_layout();
        if count == 0
            || !count.is_multiple_of(block)
            || count > i32::MAX as usize
            || bytes.len() != count / block * size
            || bytes.as_ptr().align_offset(align_of::<u32>()) != 0
        {
            return Err(invalid("invalid mapped Q8_K activation layout"));
        }
        Ok(Self {
            kind,
            count: count as i32,
            bytes,
        })
    }
}

#[cfg(test)]
const ROUTED_COLUMNS: usize = 2048;
#[cfg(test)]
const ROUTED_BYTES: usize = {
    let (elements, bytes) = ActivationType::Q8K.block_layout();
    ROUTED_COLUMNS / elements * bytes
};

#[cfg(test)]
pub(crate) struct RoutedActivation([u32; ROUTED_BYTES / size_of::<u32>()]);

#[cfg(test)]
impl Default for RoutedActivation {
    fn default() -> Self {
        Self([0; ROUTED_BYTES / size_of::<u32>()])
    }
}

#[cfg(test)]
impl RoutedActivation {
    pub(crate) fn prepare(&mut self, kernel: &RowKernel, input: &[f32]) -> io::Result<()> {
        if kernel.count as usize != ROUTED_COLUMNS || kernel.activation_type != ActivationType::Q8K
        {
            return Err(invalid(
                "routed activation requires a 2048-wide Q8_K encoder",
            ));
        }
        kernel.encode(input, &mut self.0)?;
        Ok(())
    }

    pub(crate) fn view(&self) -> Activation<'_> {
        Activation {
            kind: ActivationType::Q8K,
            count: ROUTED_COLUMNS as i32,
            bytes: packed_bytes(&self.0, ROUTED_BYTES),
        }
    }
}

fn packed_bytes(storage: &[u32], length: usize) -> &[u8] {
    assert!(length <= mem::size_of_val(storage));
    // SAFETY: the checked range contains only initialized bytes of aligned u32 storage.
    unsafe { slice::from_raw_parts(storage.as_ptr().cast(), length) }
}

impl RowKernel {
    pub fn new(kind: GgmlType, elements: usize) -> io::Result<Self> {
        let count =
            i32::try_from(elements).map_err(|_| invalid("row width exceeds GGML limits"))?;
        let (block_elements, block_bytes) = kind.block_layout();
        if elements == 0 || !elements.is_multiple_of(block_elements as usize) {
            return Err(invalid(
                "row width must be a positive multiple of the weight block",
            ));
        }
        initialize()?;
        let activation_type = ActivationType::from_weight(kind);
        let (activation_block, activation_block_bytes) = activation_type.block_layout();
        let row_bytes = elements / block_elements as usize * block_bytes as usize;
        let activation_bytes = elements / activation_block * activation_block_bytes;
        let mut native = NativeKernel::default();
        // SAFETY: the enum discriminant is a supported GGML type, count is in range,
        // and native is writable with the layout declared by row_kernels.c.
        let found = unsafe { qwenstein_ggml_row_kernel(kind as i32, count, &mut native) };
        let (Some(decode), Some(encode), Some(dot)) = (native.decode, native.encode, native.dot)
        else {
            return Err(invalid("GGML did not provide the required row operations"));
        };
        if found != 1
            || native.row_bytes != row_bytes
            || native.activation_bytes != activation_bytes
            || native.activation_type != activation_type as i32
        {
            return Err(invalid(
                "GGML row layout disagrees with the pinned weight and activation formats",
            ));
        }
        Ok(Self {
            kind,
            count,
            row_bytes,
            activation_bytes,
            activation_type,
            decode,
            encode,
            dot,
        })
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Number of aligned four-byte words of scratch required to encode an activation.
    /// F32 is borrowed directly and needs no scratch.
    pub fn activation_words(&self) -> usize {
        if self.activation_type == ActivationType::F32 {
            return 0;
        }
        self.activation_bytes.div_ceil(mem::size_of::<u32>())
    }

    pub fn decode(&self, weights: &[u8], output: &mut [f32]) -> io::Result<()> {
        self.check_weights(weights)?;
        if output.len() != self.count as usize {
            return Err(invalid("decoded output has the wrong row width"));
        }
        // SAFETY: the exact row length and input pointer alignment were checked.
        // Rust's borrowing rules keep the input and writable FP32 output disjoint.
        unsafe {
            (self.decode)(
                weights.as_ptr().cast(),
                output.as_mut_ptr(),
                i64::from(self.count),
            )
        };
        Ok(())
    }

    pub fn encode<'a>(
        &self,
        input: &'a [f32],
        storage: &'a mut [u32],
    ) -> io::Result<Activation<'a>> {
        if input.len() != self.count as usize {
            return Err(invalid("activation input has the wrong row width"));
        }
        let storage = storage
            .get_mut(..self.activation_words())
            .ok_or_else(|| invalid("activation scratch is too small"))?;
        self.activation_type.validate(input)?;
        let bytes = if self.activation_type == ActivationType::F32 {
            // SAFETY: the initialized F32 input is exactly activation_bytes long.
            unsafe { slice::from_raw_parts(input.as_ptr().cast(), self.activation_bytes) }
        } else {
            if self.activation_type == ActivationType::Q8K {
                // GGML leaves the sub-block sums untouched for an all-zero block.
                storage.fill(0);
            }
            // SAFETY: the typed scratch is sufficiently large and four-byte aligned.
            // The checked input has the promised length and is disjoint from scratch.
            unsafe {
                (self.encode)(
                    input.as_ptr(),
                    storage.as_mut_ptr().cast(),
                    i64::from(self.count),
                );
            };
            packed_bytes(storage, self.activation_bytes)
        };
        Ok(Activation {
            kind: self.activation_type,
            count: self.count,
            bytes,
        })
    }

    pub fn dot(&self, weights: &[u8], input: &Activation<'_>) -> io::Result<f32> {
        self.check_weights(weights)?;
        if input.kind != self.activation_type || input.count != self.count {
            return Err(invalid("encoded activation does not match this row kernel"));
        }
        let mut result = 0.0;
        // SAFETY: input and weights match this kernel's lengths and alignment.
        // GGML expects zero row strides and nrc=1 for a single dot.
        unsafe {
            (self.dot)(
                self.count,
                &mut result,
                0,
                weights.as_ptr().cast(),
                0,
                input.bytes.as_ptr().cast(),
                0,
                1,
            );
        }
        Ok(result)
    }

    fn check_weights(&self, weights: &[u8]) -> io::Result<()> {
        let alignment = match self.kind {
            GgmlType::F32 | GgmlType::Q4K | GgmlType::Q5K => 4,
            _ => 2,
        };
        if weights.len() != self.row_bytes || !weights.as_ptr().addr().is_multiple_of(alignment) {
            return Err(invalid("weight row has the wrong byte length or alignment"));
        }
        Ok(())
    }
}

fn invalid(detail: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, detail)
}

#[cfg(test)]
#[path = "quant/tests.rs"]
mod tests;
