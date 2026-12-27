use crate::{
    embedding::Rows,
    gguf::{GgmlType, Model},
    quant::RowKernel,
};
use std::{
    ffi::{CStr, OsStr, c_char, c_void},
    mem,
    os::windows::ffi::OsStrExt,
    path::Path,
    ptr,
};

type Address = *mut c_void;
type SharedBatch = unsafe extern "C" fn(
    *const Address,
    Address,
    i32,
    Address,
    Address,
    Address,
    Address,
    Address,
    Address,
) -> i32;

unsafe extern "system" {
    fn LoadLibraryW(path: *const u16) -> Address;
    fn GetProcAddress(module: Address, name: *const c_char) -> Address;
    fn FreeLibrary(module: Address) -> i32;
}

unsafe extern "C" {
    fn qw_mmq_packed_bytes(k: i32, n: i32) -> usize;
    fn qw_mmq_tile_bytes(n: i32, experts: i32) -> usize;
    fn qw_mmq_pack(
        kind: i32,
        x: *const f32,
        rows: *const i32,
        packed: Address,
        k: i32,
        n: i32,
        stream: Address,
    ) -> i32;
    fn qw_mmq(
        kind: i32,
        w: Address,
        packed: Address,
        y: Address,
        m: i32,
        n: i32,
        k: i32,
        stream: Address,
    ) -> i32;
    fn qw_mmq_ids(
        kind: i32,
        pool: Address,
        stride: usize,
        slots: *const i32,
        rows: *const i32,
        offsets: *const i32,
        x: *const f32,
        packed: Address,
        tiles: Address,
        y: Address,
        m: i32,
        n: i32,
        k: i32,
        experts: i32,
        stream: Address,
    ) -> i32;
    fn qw_mmq_time(
        kind: i32,
        w: Address,
        packed: Address,
        y: Address,
        m: i32,
        n: i32,
        k: i32,
        micros: *mut f32,
    ) -> i32;
    fn qw_quantize_q8_1(x: *const f32, xq: Address, k: i32, cols: i32, stream: Address) -> i32;
    fn qw_mmvq(
        kind: i32,
        w: Address,
        row: i64,
        xq: Address,
        y: Address,
        k: i32,
        m: i32,
        cols: i32,
        stream: Address,
    ) -> i32;
    fn qw_mmvq_ids(
        kind: i32,
        w: Address,
        row: i64,
        xq: Address,
        ids: Address,
        y: Address,
        k: i32,
        m: i32,
        cols: i32,
        stream: Address,
    ) -> i32;
    fn qw_gemv_bf16(
        w: Address,
        x: Address,
        y: Address,
        k: i32,
        m: i32,
        cols: i32,
        stream: Address,
    ) -> i32;
    fn qw_gemv_f32(
        w: Address,
        x: Address,
        y: Address,
        k: i32,
        m: i32,
        cols: i32,
        stream: Address,
    ) -> i32;
}

struct Library(Address);

impl Library {
    fn open(path: &OsStr) -> Self {
        let wide: Vec<_> = path.encode_wide().chain([0]).collect();
        let library = unsafe { LoadLibraryW(wide.as_ptr()) };
        assert!(
            !library.is_null(),
            "load {path:?}: {}",
            std::io::Error::last_os_error()
        );
        Self(library)
    }

    // Each caller declares the signature of the CUDA or projector ABI it loads.
    unsafe fn symbol<F: Copy>(&self, name: &CStr) -> F {
        let function = unsafe { GetProcAddress(self.0, name.as_ptr()) };
        assert!(!function.is_null(), "missing {name:?}");
        assert_eq!(size_of::<F>(), size_of::<Address>());
        unsafe { mem::transmute_copy(&function) }
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { FreeLibrary(self.0) };
    }
}

struct Device<'a> {
    runtime: &'a Library,
    ptr: Address,
    bytes: usize,
}

impl<'a> Device<'a> {
    fn new(runtime: &'a Library, bytes: usize) -> Self {
        let mut ptr = ptr::null_mut();
        unsafe {
            let allocate: unsafe extern "system" fn(*mut Address, usize) -> i32 =
                runtime.symbol(c"cudaMalloc");
            assert_eq!(allocate(&mut ptr, bytes), 0);
        }
        Self {
            runtime,
            ptr,
            bytes,
        }
    }

    fn upload<T>(&self, slice: &[T]) {
        assert!(size_of_val(slice) <= self.bytes);
        unsafe { self.copy(self.ptr, slice.as_ptr().cast(), size_of_val(slice), 1) }
    }

    fn download(&self, output: &mut [f32]) {
        assert!(size_of_val(output) <= self.bytes);
        unsafe { self.copy(output.as_mut_ptr().cast(), self.ptr, size_of_val(output), 2) }
    }

    unsafe fn copy(&self, dst: Address, src: *const c_void, bytes: usize, kind: i32) {
        unsafe {
            let copy: unsafe extern "system" fn(Address, *const c_void, usize, i32) -> i32 =
                self.runtime.symbol(c"cudaMemcpy");
            assert_eq!(copy(dst, src, bytes, kind), 0, "cudaMemcpy kind={kind}");
        }
    }
}

impl Drop for Device<'_> {
    fn drop(&mut self) {
        unsafe {
            let free: unsafe extern "system" fn(Address) -> i32 = self.runtime.symbol(c"cudaFree");
            free(self.ptr);
        }
    }
}

fn projector(library: &Library, kind: GgmlType, bytes: &[u8], x: &[f32], y: &mut [f32]) {
    // These are the same `qwencuda_*` functions used by CudaProjector. The raw
    // loader lets the oracle upload a matrix sliced out of a 3D expert tensor.
    unsafe {
        let open: unsafe extern "C" fn(*mut Address) -> i32 = library.symbol(c"qwencuda_open");
        let load: unsafe extern "C" fn(
            Address,
            i32,
            i32,
            i32,
            *const u8,
            usize,
            *mut usize,
        ) -> i32 = library.symbol(c"qwencuda_load");
        let project: unsafe extern "C" fn(
            Address,
            usize,
            *const f32,
            usize,
            *mut f32,
            usize,
        ) -> i32 = library.symbol(c"qwencuda_project");
        let close: unsafe extern "C" fn(Address) = library.symbol(c"qwencuda_close");
        let mut ctx = ptr::null_mut();
        assert_eq!(open(&mut ctx), 0);
        let mut index = 0;
        let loaded = load(
            ctx,
            kind as i32,
            x.len() as i32,
            y.len() as i32,
            bytes.as_ptr(),
            bytes.len(),
            &mut index,
        );
        let projected = if loaded == 0 {
            project(ctx, index, x.as_ptr(), x.len(), y.as_mut_ptr(), y.len())
        } else {
            -1
        };
        close(ctx);
        assert_eq!(loaded, 0);
        assert_eq!(projected, 0);
    }
}

fn compare(label: &str, expected: &[f32], candidate: &[f32], exact: &[f64]) {
    let norm = |data: &[f32]| {
        data.iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let denom = exact.iter().map(|&x| x * x).sum::<f64>().sqrt();
    let error = |data: &[f32]| {
        data.iter()
            .zip(exact)
            .map(|(&a, &b)| (f64::from(a) - b).powi(2))
            .sum::<f64>()
            .sqrt()
            / denom
    };
    let cosine = expected
        .iter()
        .zip(candidate)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum::<f64>()
        / (norm(expected) * norm(candidate));
    let (base, new) = (error(expected), error(candidate));
    println!("{label}: cosine={cosine:.9}, relL2={new:.9}, reference_relL2={base:.9}");
    assert!(new <= 1.5 * base + 1e-6 && cosine >= 0.9999, "{label}");
}

#[test]
#[ignore = "requires the M7 shared capture, original GGUF shards and exclusive RTX Ada device"]
fn prefill_shared_layer0_spike() {
    let library = Library::open(OsStr::new("qwenstein_backend.dll"));
    let shared: SharedBatch = unsafe { library.symbol(c"qw_shared_batch") };
    let original = |var| std::env::var_os(var).unwrap_or_else(|| panic!("set {var}"));
    let trace = original("QWEN_SHARED_ORACLE");
    let read = |name| {
        let bytes = std::fs::read(Path::new(&trace).join(name)).unwrap();
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    let input = read("input.bin");
    let expected = read("shared.bin");
    let expected_scale = read("shared_sigmoid.bin");
    assert_eq!(
        (input.len(), expected.len(), expected_scale.len()),
        (2048, 2048, 1)
    );

    let model = Model::open(original("QWEN_SHARD1"), original("QWEN_SHARD2")).unwrap();
    let weights = unsafe { model.map_weights().unwrap() };
    let names = [
        "blk.0.ffn_gate_inp_shexp.weight",
        "blk.0.ffn_gate_shexp.weight",
        "blk.0.ffn_up_shexp.weight",
        "blk.0.ffn_down_shexp.weight",
    ];
    let tensors = names.map(|name| weights.get(name).unwrap());
    let cuda = Library::open(OsStr::new("cudart64_13.dll"));
    let device_weights = tensors.each_ref().map(|&(_, bytes)| {
        let device = Device::new(&cuda, bytes.len());
        device.upload(bytes);
        device
    });
    let pointers = device_weights.each_ref().map(|device| device.ptr);
    let rows: usize = std::env::var("QWEN_SHARED_SPIKE_ROWS")
        .ok()
        .map(|value| value.parse().unwrap())
        .unwrap_or(1);
    assert!((1..=4096).contains(&rows));
    let row_count = rows as i32;
    let x = Device::new(&cuda, rows * size_of_val(input.as_slice()));
    x.upload(&input.repeat(rows));
    let packed = Device::new(&cuda, unsafe { qw_mmq_packed_bytes(2048, row_count) });
    let gate = Device::new(&cuda, rows * 512 * size_of::<f32>());
    let up = Device::new(&cuda, rows * 512 * size_of::<f32>());
    let down = Device::new(&cuda, rows * 2048 * size_of::<f32>());
    let scale = Device::new(&cuda, rows * size_of::<f32>());
    assert_eq!(
        unsafe {
            shared(
                pointers.as_ptr(),
                x.ptr,
                row_count,
                packed.ptr,
                gate.ptr,
                up.ptr,
                down.ptr,
                scale.ptr,
                ptr::null_mut(),
            )
        },
        0
    );
    let mut intermediate = vec![0.0; rows * 512];
    for (projection, output) in [("gate", &gate), ("activated up", &up)] {
        output.download(&mut intermediate);
        let invalid = intermediate.iter().position(|value| !value.is_finite());
        assert!(
            invalid.is_none(),
            "rows={rows} {projection} nonfinite at {invalid:?}"
        );
    }
    let mut scale_value = vec![0.0; rows];
    let mut candidate = vec![0.0; rows * input.len()];
    scale.download(&mut scale_value);
    down.download(&mut candidate);
    assert!(
        candidate.iter().all(|value| value.is_finite()),
        "rows={rows} down nonfinite"
    );
    for (output, scale) in candidate.chunks_exact_mut(input.len()).zip(scale_value) {
        let scale_delta = (scale - expected_scale[0]).abs();
        assert!(
            scale_delta <= 1e-4 * expected_scale[0].abs(),
            "shared scale delta={scale_delta}"
        );
        for value in output {
            *value *= scale;
        }
    }

    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    let exact_project = |matrix: usize, x: &[f64]| -> Vec<f64> {
        let (tensor, bytes) = tensors[matrix];
        assert_eq!(tensor.dimensions[0] as usize, x.len());
        let row = RowKernel::new(tensor.kind, x.len()).unwrap();
        let mut dequant = vec![0.0; x.len()];
        bytes
            .chunks_exact(row.row_bytes())
            .map(|bytes| {
                row.decode(bytes, &mut dequant).unwrap();
                dequant.iter().zip(x).map(|(&w, &x)| f64::from(w) * x).sum()
            })
            .collect()
    };
    let x64: Vec<_> = input.into_iter().map(f64::from).collect();
    let router: f64 = tensors[0]
        .1
        .chunks_exact(4)
        .zip(&x64)
        .map(|(word, &x)| f64::from(f32::from_le_bytes(word.try_into().unwrap())) * x)
        .sum();
    let activation: Vec<_> = exact_project(1, &x64)
        .into_iter()
        .zip(exact_project(2, &x64))
        .map(|(gate, up)| up * gate * sigmoid(gate))
        .collect();
    let exact: Vec<_> = exact_project(3, &activation)
        .into_iter()
        .map(|value| value * sigmoid(router))
        .collect();
    let label = format!("E7a v1 layer 0 shared, rows={rows}");
    compare(&label, &expected, &candidate[..expected.len()], &exact);
    for row in candidate.chunks_exact(expected.len()).skip(1) {
        assert_eq!(
            row,
            &candidate[..expected.len()],
            "identical input rows differ"
        );
    }
}

struct DoubleBlas<'a> {
    library: &'a Library,
    handle: Address,
}

impl<'a> DoubleBlas<'a> {
    fn open(library: &'a Library) -> Self {
        let mut handle = ptr::null_mut();
        unsafe {
            let create: unsafe extern "system" fn(*mut Address) -> i32 =
                library.symbol(c"cublasCreate_v2");
            assert_eq!(create(&mut handle), 0);
        }
        Self { library, handle }
    }

    fn project(&self, cuda: &Library, weights: &[u8], input: &[f64], k: usize) -> Vec<f64> {
        let row = RowKernel::new(GgmlType::Q8_0, k).unwrap();
        let m = weights.len() / row.row_bytes();
        let n = input.len() / k;
        let mut dequantized = Vec::with_capacity(m * k);
        let mut temporary = vec![0.0; k];
        for bytes in weights.chunks_exact(row.row_bytes()) {
            row.decode(bytes, &mut temporary).unwrap();
            dequantized.extend(temporary.iter().copied().map(f64::from));
        }
        let w = Device::new(cuda, size_of_val(dequantized.as_slice()));
        let x = Device::new(cuda, size_of_val(input));
        let y = Device::new(cuda, m * n * size_of::<f64>());
        w.upload(&dequantized);
        x.upload(input);
        let mut output = vec![0.0; m * n];
        unsafe {
            let gemm: unsafe extern "system" fn(
                Address,
                i32,
                i32,
                i32,
                i32,
                i32,
                *const f64,
                Address,
                i32,
                Address,
                i32,
                *const f64,
                Address,
                i32,
            ) -> i32 = self.library.symbol(c"cublasDgemm_v2");
            assert_eq!(
                gemm(
                    self.handle,
                    1,
                    0,
                    m as i32,
                    n as i32,
                    k as i32,
                    &1.0,
                    w.ptr,
                    k as i32,
                    x.ptr,
                    k as i32,
                    &0.0,
                    y.ptr,
                    m as i32
                ),
                0
            );
            y.copy(
                output.as_mut_ptr().cast(),
                y.ptr,
                size_of_val(output.as_slice()),
                2,
            );
        }
        output
    }
}

impl Drop for DoubleBlas<'_> {
    fn drop(&mut self) {
        unsafe {
            let destroy: unsafe extern "system" fn(Address) -> i32 =
                self.library.symbol(c"cublasDestroy_v2");
            destroy(self.handle);
        }
    }
}

fn shared_probe(
    cuda: &Library,
    native: SharedBatch,
    weights: &[Address; 4],
    mixed: &[f32],
    rows: usize,
) -> [Vec<f32>; 4] {
    let packed = Device::new(cuda, unsafe { qw_mmq_packed_bytes(2048, rows as i32) });
    let x = Device::new(cuda, size_of_val(mixed));
    let widths = [512, 512, 2048, 1];
    let [gate, up, down, scale] =
        widths.map(|width| Device::new(cuda, rows * width * size_of::<f32>()));
    x.upload(mixed);
    assert_eq!(
        unsafe {
            native(
                weights.as_ptr(),
                x.ptr,
                rows as i32,
                packed.ptr,
                gate.ptr,
                up.ptr,
                down.ptr,
                scale.ptr,
                ptr::null_mut(),
            )
        },
        0
    );
    let devices = [gate, up, down, scale];
    std::array::from_fn(|i| {
        let mut values = vec![0.0; rows * widths[i]];
        devices[i].download(&mut values);
        values
    })
}

#[test]
#[ignore = "requires original GGUF shards, the fixture and exclusive RTX Ada device"]
fn prefill_shared_batch_vs_step() {
    use crate::{bench_fixture::Fixture, runtime::Session};
    use std::sync::Arc;

    const ROWS: usize = 3584;
    const WIDTH: usize = 2048;
    let original = |var| std::env::var_os(var).unwrap_or_else(|| panic!("set {var}"));
    let model = Arc::new(Model::open(original("QWEN_SHARD1"), original("QWEN_SHARD2")).unwrap());
    let weights = unsafe { model.map_weights().unwrap() };
    let fixture = Fixture::read(Path::new("tests/fixtures/fixture_4k.json")).unwrap();
    assert_eq!(fixture.prompt_ids.len(), ROWS);
    let mut captured = vec![f32::NAN; 3 * ROWS * WIDTH];
    {
        let mut session =
            Session::load_profile(Arc::clone(&model), &weights, 4096, false, None, false).unwrap();
        let first = session
            .prefill_mixed_for_test(&fixture.prompt_ids, &mut captured)
            .unwrap();
        assert_eq!(first, 283);
    }
    let library = Library::open(OsStr::new("qwenstein_backend.dll"));
    let batch = unsafe { library.symbol(c"qw_shared_batch") };
    let step = unsafe { library.symbol(c"qw_shared_step_probe") };
    let cuda = Library::open(OsStr::new("cudart64_13.dll"));
    let blas_library = Library::open(OsStr::new("cublas64_13.dll"));
    let blas = DoubleBlas::open(&blas_library);
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());

    for (layer, mixed) in [0, 20, 39]
        .into_iter()
        .zip(captured.chunks_exact(ROWS * WIDTH))
    {
        assert!(
            mixed.iter().all(|x| x.is_finite()),
            "captured layer {layer}"
        );
        let names = ["gate_inp", "gate", "up", "down"]
            .map(|part| format!("blk.{layer}.ffn_{part}_shexp.weight"));
        let tensors = names.each_ref().map(|name| weights.get(name).unwrap().1);
        let gpu_weights = tensors.map(|bytes| {
            let buffer = Device::new(&cuda, bytes.len());
            buffer.upload(bytes);
            buffer
        });
        let pointers = gpu_weights.each_ref().map(|w| w.ptr);
        let x64: Vec<_> = mixed.iter().copied().map(f64::from).collect();
        let gate64 = blas.project(&cuda, tensors[1], &x64, WIDTH);
        let mut up64 = blas.project(&cuda, tensors[2], &x64, WIDTH);
        for (up, &gate) in up64.iter_mut().zip(&gate64) {
            *up *= gate * sigmoid(gate);
        }
        let down64 = blas.project(&cuda, tensors[3], &up64, 512);
        let router: Vec<_> = tensors[0]
            .chunks_exact(4)
            .map(|word| f64::from(f32::from_le_bytes(word.try_into().unwrap())))
            .collect();
        assert_eq!(router.len(), WIDTH);
        let scaled64: Vec<_> = x64
            .chunks_exact(WIDTH)
            .zip(down64.chunks_exact(WIDTH))
            .flat_map(|(x, d)| {
                let scale = sigmoid(x.iter().zip(&router).map(|(a, b)| a * b).sum());
                d.iter().map(move |value| value * scale)
            })
            .collect();
        for rows in [64, 513, ROWS] {
            let x = &mixed[..rows * WIDTH];
            let [cg, cu, cd, cs] = shared_probe(&cuda, step, &pointers, x, rows);
            let [bg, bu, bd, bs] = shared_probe(&cuda, batch, &pointers, x, rows);
            assert_eq!(cs, bs, "layer={layer} rows={rows} scales");
            let scaled = |down: Vec<f32>, scale: Vec<f32>| -> Vec<f32> {
                down.chunks_exact(WIDTH)
                    .zip(scale)
                    .flat_map(|(d, s)| d.iter().map(move |value| value * s))
                    .collect()
            };
            for (name, control, candidate, exact) in [
                ("gate", cg, bg, &gate64[..rows * 512]),
                ("activation", cu, bu, &up64[..rows * 512]),
                ("down", cd.clone(), bd.clone(), &down64[..rows * WIDTH]),
                (
                    "shared",
                    scaled(cd, cs),
                    scaled(bd, bs),
                    &scaled64[..rows * WIDTH],
                ),
            ] {
                compare(
                    &format!("shared {name} layer={layer} rows={rows}"),
                    &control,
                    &candidate,
                    exact,
                );
            }
        }
    }
}

fn mmq_case(
    cuda: &Library,
    name: &str,
    kind: GgmlType,
    bytes: &[u8],
    k: usize,
    m: usize,
    n: usize,
    indexed: bool,
) -> f64 {
    let row = RowKernel::new(kind, k).unwrap();
    let row_bytes = row.row_bytes();
    let matrix = m * row_bytes;
    let slot_bytes = if indexed { matrix + 64 } else { matrix };
    let mut pool = vec![0; slot_bytes * if indexed { 2 } else { 1 }];
    for (slot, plane) in pool.chunks_exact_mut(slot_bytes).enumerate() {
        plane[..matrix].copy_from_slice(&bytes[slot * matrix..(slot + 1) * matrix]);
    }
    let w = Device::new(cuda, pool.len());
    w.upload(&pool);
    let x: Vec<_> = (0..n * k)
        .map(|i| ((i.wrapping_mul(97).wrapping_add((i / k) * 131) % 997) as f32 - 498.0) / 515.0)
        .collect();
    let device_x = Device::new(cuda, size_of_val(x.as_slice()));
    device_x.upload(&x);
    let varied = Device::new(cuda, unsafe { qw_mmq_packed_bytes(k as i32, n as i32) });
    let mmvq_xq = Device::new(cuda, k / 32 * 36);
    let y = Device::new(cuda, m * n * size_of::<f32>());
    let reference = Device::new(cuda, m * n * size_of::<f32>());
    let stream = ptr::null_mut();
    let split = n.div_ceil(2);
    let row_for = |col| if indexed { n - 1 - col } else { col };
    let slot_for = |col| usize::from(indexed && col < split);
    for col in 0..n {
        let x = unsafe { device_x.ptr.cast::<f32>().add(row_for(col) * k) };
        let weight = unsafe { w.ptr.cast::<u8>().add(slot_for(col) * slot_bytes) };
        let out = unsafe { reference.ptr.cast::<f32>().add(col * m) };
        assert_eq!(
            unsafe { qw_quantize_q8_1(x, mmvq_xq.ptr, k as i32, 1, stream) },
            0
        );
        assert_eq!(
            unsafe {
                qw_mmvq(
                    kind as i32,
                    weight.cast(),
                    row_bytes as i64,
                    mmvq_xq.ptr,
                    out.cast(),
                    k as i32,
                    m as i32,
                    1,
                    stream,
                )
            },
            0
        );
    }
    let mut expected = vec![0.0; m * n];
    let mut actual = vec![0.0; m * n];
    reference.download(&mut expected);
    if indexed {
        let slots = Device::new(cuda, 2 * size_of::<i32>());
        slots.upload(&[1i32, 0]);
        let offsets = Device::new(cuda, 3 * size_of::<i32>());
        offsets.upload(&[0i32, split as i32, n as i32]);
        let rows = Device::new(cuda, n * size_of::<i32>());
        rows.upload(&(0..n as i32).rev().collect::<Vec<_>>());
        let tiles = Device::new(cuda, unsafe { qw_mmq_tile_bytes(n as i32, 2) });
        assert_eq!(
            unsafe {
                qw_mmq_ids(
                    kind as i32,
                    w.ptr,
                    slot_bytes,
                    slots.ptr.cast(),
                    rows.ptr.cast(),
                    offsets.ptr.cast(),
                    device_x.ptr.cast(),
                    varied.ptr,
                    tiles.ptr,
                    y.ptr,
                    m as i32,
                    n as i32,
                    k as i32,
                    2,
                    stream,
                )
            },
            0
        );
        y.download(&mut actual);
    } else {
        assert_eq!(
            unsafe {
                qw_mmq_pack(
                    kind as i32,
                    device_x.ptr.cast(),
                    ptr::null(),
                    varied.ptr,
                    k as i32,
                    n as i32,
                    stream,
                )
            },
            0
        );
        assert_eq!(
            unsafe {
                qw_mmq(
                    kind as i32,
                    w.ptr,
                    varied.ptr,
                    y.ptr,
                    m as i32,
                    n as i32,
                    k as i32,
                    stream,
                )
            },
            0
        );
        y.download(&mut actual);
    }
    let (ab, aa, bb) =
        expected
            .iter()
            .zip(&actual)
            .fold((0.0, 0.0, 0.0), |(ab, aa, bb), (&a, &b)| {
                let (a, b) = (f64::from(a), f64::from(b));
                (ab + a * b, aa + a * a, bb + b * b)
            });
    let cosine = ab / (aa * bb).sqrt();
    assert!(cosine >= 0.9999, "{name}/{n} full cosine {cosine}");
    let mut baseline = Vec::new();
    let mut candidate = Vec::new();
    let mut exact = Vec::new();
    let mut dequant = vec![0.0; k];
    for column in [0, n / 2, n - 1] {
        let id = row_for(column);
        let weight = slot_for(column) * matrix;
        for i in (0..m).step_by((m / 128).max(1)) {
            row.decode(&bytes[weight + i * row_bytes..][..row_bytes], &mut dequant)
                .unwrap();
            exact.push(
                dequant
                    .iter()
                    .zip(&x[id * k..][..k])
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum(),
            );
            baseline.push(expected[column * m + i]);
            candidate.push(actual[column * m + i]);
        }
    }
    compare(
        &format!("{name}/{n} indexed={indexed}, full cosine {cosine:.9}"),
        &baseline,
        &candidate,
        &exact,
    );
    if name == "blk.0.attn_qkv_gate.weight" && n == 4096 {
        let mut elapsed = 0.0;
        assert_eq!(
            unsafe {
                qw_mmq_time(
                    kind as i32,
                    w.ptr,
                    varied.ptr,
                    y.ptr,
                    m as i32,
                    n as i32,
                    k as i32,
                    &mut elapsed,
                )
            },
            0
        );
        return 2.0 * m as f64 * n as f64 * k as f64 / (f64::from(elapsed) * 1e6);
    }
    0.0
}

#[test]
#[ignore = "requires original GGUF shards and exclusive RTX Ada device"]
fn mmq_matches_mmvq() {
    let original = |var| std::env::var_os(var).unwrap_or_else(|| panic!("set {var}"));
    let model = Model::open(original("QWEN_SHARD1"), original("QWEN_SHARD2")).unwrap();
    let weights = unsafe { model.map_weights().unwrap() };
    let cuda = Library::open(OsStr::new("cudart64_13.dll"));
    let mut tops = 0.0;
    for (name, indexed, columns) in [
        ("blk.0.attn_qkv_gate.weight", false, &[1, 16, 512, 4096][..]),
        ("blk.0.hc_attn_down_inject.weight", false, &[1, 16][..]),
        ("blk.20.ffn_gate_exps.weight", true, &[1, 16, 512, 4096][..]),
        ("blk.0.ffn_gate_exps.weight", true, &[16][..]),
        ("blk.32.ffn_gate_exps.weight", true, &[16][..]),
        ("blk.35.ffn_down_exps.weight", true, &[16][..]),
    ] {
        let (info, bytes) = weights.get(name).unwrap();
        let (k, m) = (info.dimensions[0] as usize, info.dimensions[1] as usize);
        for &n in columns {
            let t = mmq_case(&cuda, name, info.kind, bytes, k, m, n, indexed);
            tops = f64::max(tops, t);
        }
    }
    println!("attn_qkv_gate, 4096 columns: {tops:.3} TOPS");
    assert!(tops >= 60.0, "E1 throughput {tops:.3} TOPS");
}

#[test]
#[ignore = "requires the original GGUF shards, an RTX Ada GPU and the pinned qwencuda projector DLL"]
fn mmvq_matches_ggml_cuda() {
    let original = |var| std::env::var_os(var).unwrap_or_else(|| panic!("set {var}"));
    let model = Model::open(original("QWEN_SHARD1"), original("QWEN_SHARD2")).unwrap();
    let weights = unsafe { model.map_weights().unwrap() };
    let cuda = Library::open(OsStr::new("cudart64_13.dll"));
    let dir = original("QWENSTEIN_CUDA_LIB_DIR");
    let oracle = Library::open(Path::new(&dir).join("qwenstein_cuda.dll").as_os_str());
    let stream = ptr::null_mut();

    for (name, expert, row_limit) in [
        ("blk.0.attn_qkv_gate.weight", 0, usize::MAX),
        ("blk.20.ffn_gate_exps.weight", 7, usize::MAX),
        ("blk.35.ffn_down_exps.weight", 3, usize::MAX),
        ("output.weight", 0, usize::MAX),
        ("blk.32.ffn_gate_exps.weight", 1, usize::MAX),
        ("blk.0.ffn_gate_exps.weight", 1, usize::MAX),
        ("per_layer_token_embd.weight", 0, 512),
        ("blk.3.indexer.q_proj.weight", 0, usize::MAX),
        ("blk.0.ffn_gate_inp.weight", 0, usize::MAX),
    ] {
        let (tensor, packed) = weights
            .get(name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let (k, full_rows) = (tensor.dimensions[0] as usize, tensor.dimensions[1] as usize);
        let m = full_rows.min(row_limit);
        let row = RowKernel::new(tensor.kind, k).unwrap();
        let row_bytes = row.row_bytes();
        let matrix_bytes = m * row_bytes;
        let offset = expert * full_rows * row_bytes;
        let packed = &packed[offset..offset + matrix_bytes];
        let device_w = Device::new(&cuda, packed.len());
        device_w.upload(packed);
        let mut x = vec![0.0f32; k * 8];
        for (i, value) in x[..k].iter_mut().enumerate() {
            *value = ((i * 97 % 451) as f32 - 225.0) / 231.0;
        }
        let device_x = Device::new(&cuda, size_of_val(x.as_slice()));
        device_x.upload(&x);
        let device_y = Device::new(&cuda, m * 8 * size_of::<f32>());
        let mut expected = vec![0.0; m];
        let mut actual = vec![0.0; m * 8];
        let mut dequant = vec![0.0; k];
        let mut ref64 = vec![0.0; m];
        for (bytes, result) in packed.chunks_exact(row_bytes).zip(&mut ref64) {
            row.decode(bytes, &mut dequant).unwrap();
            *result = dequant
                .iter()
                .zip(&x)
                .map(|(&w, &input)| f64::from(w) * f64::from(input))
                .sum();
        }
        if matches!(tensor.kind, GgmlType::Bf16 | GgmlType::F32) {
            let gemv = if tensor.kind == GgmlType::Bf16 {
                qw_gemv_bf16
            } else {
                qw_gemv_f32
            };
            let rows = Rows::load(&weights, name, k, m).unwrap();
            let mut scratch = vec![0; row.activation_words()];
            rows.project(&x[..k], &mut expected, &mut scratch).unwrap();
            assert_eq!(
                unsafe {
                    gemv(
                        device_w.ptr,
                        device_x.ptr,
                        device_y.ptr,
                        k as i32,
                        m as i32,
                        8,
                        stream,
                    )
                },
                0
            );
            device_y.download(&mut actual);
            compare(name, &expected, &actual[..m], &ref64);
            assert!(actual[m..].iter().all(|&x| x == 0.0));
            continue;
        }

        projector(&oracle, tensor.kind, packed, &x[..k], &mut expected);
        let device_xq = Device::new(&cuda, 8 * k / 32 * 36);
        assert_eq!(
            unsafe { qw_quantize_q8_1(device_x.ptr.cast(), device_xq.ptr, k as i32, 8, stream) },
            0
        );
        for cols in [1, 8] {
            assert_eq!(
                unsafe {
                    qw_mmvq(
                        tensor.kind as i32,
                        device_w.ptr,
                        row_bytes as i64,
                        device_xq.ptr,
                        device_y.ptr,
                        k as i32,
                        m as i32,
                        cols,
                        stream,
                    )
                },
                0
            );
            device_y.download(&mut actual[..m * cols as usize]);
            compare(
                &format!("{name}, MMVQ-{cols}"),
                &expected,
                &actual[..m],
                &ref64,
            );
            if cols == 1 {
                let changed = expected
                    .iter()
                    .zip(&actual)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                println!("{name}: MMVQ-1 vs pinned projector: {changed} differing FP32 results");
                assert_eq!(
                    changed, 0,
                    "{name}: one-column oracle must be bitwise when it uses MMVQ"
                );
            } else {
                assert!(actual[m..].iter().all(|&x| x == 0.0));
            }
        }

        let slots = if expert > 0 {
            let mut pool = vec![0; matrix_bytes * 2];
            pool[matrix_bytes..].copy_from_slice(packed);
            let device_slots = Device::new(&cuda, pool.len());
            device_slots.upload(&pool);
            Some(device_slots)
        } else {
            None
        };
        let ids = Device::new(&cuda, 8 * size_of::<i32>());
        ids.upload(&[i32::from(slots.is_some()), -1, -1, -1, -1, -1, -1, -1]);
        assert_eq!(
            unsafe {
                qw_mmvq_ids(
                    tensor.kind as i32,
                    slots.as_ref().unwrap_or(&device_w).ptr,
                    row_bytes as i64,
                    device_xq.ptr,
                    ids.ptr,
                    device_y.ptr,
                    k as i32,
                    m as i32,
                    8,
                    stream,
                )
            },
            0
        );
        device_y.download(&mut actual);
        compare(&format!("{name}, indexed"), &expected, &actual[..m], &ref64);
        assert!(actual[m..].iter().all(|&x| x == 0.0));
    }
}

#[test]
#[ignore = "requires the original GGUF shards and an RTX Ada GPU"]
fn paired_gemv_preserves_single_column_results() {
    let model = Model::open(
        std::env::var_os("QWEN_SHARD1").unwrap(),
        std::env::var_os("QWEN_SHARD2").unwrap(),
    )
    .unwrap();
    let weights = unsafe { model.map_weights().unwrap() };
    let cuda = Library::open(OsStr::new("cudart64_13.dll"));
    for name in ["blk.0.ffn_gate_inp.weight", "blk.3.indexer.q_proj.weight"] {
        let (tensor, packed) = weights.get(name).unwrap();
        let gemv = match tensor.kind {
            GgmlType::F32 => qw_gemv_f32,
            GgmlType::Bf16 => qw_gemv_bf16,
            kind => panic!("unexpected {name} type {kind:?}"),
        };
        let k = tensor.dimensions[0] as usize;
        let m = 131;
        assert!(tensor.dimensions[1] as usize >= m);
        let row_bytes = RowKernel::new(tensor.kind, k).unwrap().row_bytes();
        let matrix = &packed[..m * row_bytes];
        let input: Vec<f32> = (0..k * 128)
            .map(|i| ((i * 97 % 451) as f32 - 225.0) / 231.0)
            .collect();
        let w = Device::new(&cuda, matrix.len());
        let x = Device::new(&cuda, size_of_val(input.as_slice()));
        let reference = Device::new(&cuda, 128 * m * size_of::<f32>());
        let candidate = Device::new(&cuda, reference.bytes);
        w.upload(matrix);
        x.upload(&input);

        for column in 0..128 {
            assert_eq!(
                unsafe {
                    gemv(
                        w.ptr,
                        x.ptr.cast::<f32>().wrapping_add(column * k).cast(),
                        reference.ptr.cast::<f32>().wrapping_add(column * m).cast(),
                        k as i32,
                        m as i32,
                        1,
                        ptr::null_mut(),
                    )
                },
                0,
                "{name}, column {column}"
            );
        }
        let mut expected = vec![0.0; 128 * m];
        reference.download(&mut expected);
        for columns in [63, 64, 65, 66, 128] {
            let mut actual = vec![f32::NAN; columns * m];
            candidate.upload(&actual);
            assert_eq!(
                unsafe {
                    gemv(
                        w.ptr,
                        x.ptr,
                        candidate.ptr,
                        k as i32,
                        m as i32,
                        columns as i32,
                        ptr::null_mut(),
                    )
                },
                0
            );
            candidate.download(&mut actual);
            for (index, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                assert!(b.is_finite(), "{name}, reference index {index}");
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{name}, {columns} columns, index {index}"
                );
            }
            println!("{name}: {columns} columns, {m} rows equal to the one-column path");
        }
    }
}
