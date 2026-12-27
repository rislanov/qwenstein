use memmap2::{Mmap, MmapOptions};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

#[cfg(windows)]
use std::os::windows::fs::OpenOptionsExt;

const MAX_DIRECTORY_BYTES: u64 = 16 * 1024 * 1024;
const TOTAL_TENSORS: usize = 912;
const PLE_NAME: &str = "per_layer_token_embd.weight";
pub(crate) const QWEN4_VOCAB_SIZE: u64 = 248_320;
// SHA-256 of each published GGUF's bytes from magic through the aligned metadata
// and tensor directory. Weight payload identity is verified separately.
const PINNED_HEADERS: [(u64, &str); 2] = [
    (
        11_006_560,
        "b6bf8b4290f9d9dc7cfb120349aea34d7b10e136def849cd04461dbb7c0b8c64",
    ),
    (
        192,
        "32f2c96b5a92756a497112459f901baf16d8f3d27729c412b6cbd9b8dfd114ad",
    ),
];

// Publisher file pins for opt-in modes that bind a trained adapter to this base.
#[cfg(feature = "ggml-cpu")]
const PINNED_PAYLOADS: [(u64, &str); 2] = [
    (
        23_664_328_800,
        "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433",
    ),
    (
        11_520_258_240,
        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    ),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Iq4Nl = 20,
    Iq4Xs = 23,
    Bf16 = 30,
}

impl GgmlType {
    fn from_id(id: u32) -> io::Result<Self> {
        use GgmlType::*;
        match id {
            0 => Ok(F32),
            1 => Ok(F16),
            8 => Ok(Q8_0),
            12 => Ok(Q4K),
            13 => Ok(Q5K),
            14 => Ok(Q6K),
            20 => Ok(Iq4Nl),
            23 => Ok(Iq4Xs),
            30 => Ok(Bf16),
            _ => Err(invalid(format!("unsupported GGML type {id}"))),
        }
    }

    pub const fn block_layout(self) -> (u64, u64) {
        use GgmlType::*;
        match self {
            F32 => (1, 4),
            F16 | Bf16 => (1, 2),
            Q8_0 => (32, 34),
            Q4K => (256, 144),
            Q5K => (256, 176),
            Q6K => (256, 210),
            Iq4Nl => (32, 18),
            Iq4Xs => (256, 136),
        }
    }
}

#[derive(Debug)]
pub struct Tensor {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub kind: GgmlType,
    pub file_offset: u64,
    pub byte_size: u64,
}

pub struct Model {
    shards: [Shard; 2],
}

struct Shard {
    file: File,
    file_len: u64,
    directory: Directory,
}

struct Directory {
    architecture: Option<String>,
    ordinal: Option<u16>,
    shard_count: Option<u16>,
    split_tensor_count: Option<i32>,
    data_start: u64,
    tensors: Vec<Tensor>,
    tokenizer: TokenizerOffsets,
}

#[derive(Default)]
struct TokenizerOffsets {
    tokens: Option<u64>,
    types: Option<u64>,
    template: Option<u64>,
}

pub(crate) struct TokenizerSource {
    pub tokens: Vec<String>,
    pub types: Vec<u32>,
    pub template: String,
}

impl Model {
    /// Checks and opens the pinned Qwen4 directories in either shard order.
    /// The pinned artifact's full-file SHA-256 validation is an external gate.
    pub fn open(shard_a: impl AsRef<Path>, shard_b: impl AsRef<Path>) -> io::Result<Self> {
        Self::from_shards([
            Shard::open(shard_a.as_ref())?,
            Shard::open(shard_b.as_ref())?,
        ])
    }

    fn from_shards(mut shards: [Shard; 2]) -> io::Result<Self> {
        if shards[0].directory.ordinal == Some(1) {
            shards.swap(0, 1);
        }
        validate_pair(&shards[0].directory, &shards[1].directory)?;
        for (index, shard) in shards.iter().enumerate() {
            shard.check_header(index)?;
        }
        Ok(Self { shards })
    }

    /// Yields the one-based shard ordinal and tensor in directory order.
    pub fn tensors(&self) -> impl Iterator<Item = (usize, &Tensor)> {
        self.shards.iter().enumerate().flat_map(|(index, shard)| {
            shard
                .directory
                .tensors
                .iter()
                .map(move |tensor| (index + 1, tensor))
        })
    }

    /// Read vocabulary data on demand so directory inspection stays lightweight.
    pub(crate) fn tokenizer_source(&mut self) -> io::Result<TokenizerSource> {
        let shard = &mut self.shards[0];
        let offsets = &shard.directory.tokenizer;
        let limit = shard.directory.data_start;
        let mut tokens = tokenizer_field(&mut shard.file, limit, offsets.tokens, "tokens")?;
        tokens.vocab_array(8)?;
        let tokens = (0..QWEN4_VOCAB_SIZE)
            .map(|_| tokens.string())
            .collect::<io::Result<Vec<_>>>()?;
        let mut types = tokenizer_field(&mut shard.file, limit, offsets.types, "token_type")?;
        types.vocab_array(5)?;
        let types = (0..QWEN4_VOCAB_SIZE)
            .map(|_| types.u32())
            .collect::<io::Result<Vec<_>>>()?;
        let template =
            tokenizer_field(&mut shard.file, limit, offsets.template, "chat_template")?.string()?;
        Ok(TokenizerSource {
            tokens,
            types,
            template,
        })
    }

    /// Memory-maps the weight files without reading or repacking their payloads.
    ///
    /// # Safety
    ///
    /// Both files must remain unchanged from the time the model was opened
    /// until the returned mappings and every borrowed weight slice are dropped.
    /// On Windows Qwenstein holds handles that deny ordinary write/delete access.
    pub unsafe fn map_weights(&self) -> io::Result<MappedWeights<'_>> {
        // SAFETY: backing-file immutability is the caller's contract.
        let maps = unsafe {
            [
                MmapOptions::new().map(&self.shards[0].file)?,
                MmapOptions::new().map(&self.shards[1].file)?,
            ]
        };
        for (map, shard) in maps.iter().zip(&self.shards) {
            if map.len() as u64 != shard.file_len {
                return Err(invalid(
                    "shard length changed after its directory was checked",
                ));
            }
        }
        Ok(MappedWeights { model: self, maps })
    }
}

fn tokenizer_field<'a>(
    file: &'a mut File,
    limit: u64,
    offset: Option<u64>,
    label: &str,
) -> io::Result<Reader<&'a mut File>> {
    let pos = offset.ok_or_else(|| invalid(format!("missing GGUF tokenizer {label}")))?;
    file.seek(SeekFrom::Start(pos))?;
    Ok(Reader {
        input: BufReader::new(file),
        pos,
        limit,
    })
}

pub struct MappedWeights<'a> {
    model: &'a Model,
    maps: [Mmap; 2],
}

impl MappedWeights<'_> {
    #[cfg(all(feature = "runtime", windows))]
    pub(crate) fn files(&self) -> [&File; 2] {
        self.model.shards.each_ref().map(|shard| &shard.file)
    }

    #[cfg(all(feature = "runtime", windows))]
    pub(crate) fn tensor_location(&self, name: &str) -> Option<(usize, u64, u64)> {
        self.model
            .tensors()
            .find(|(_, tensor)| tensor.name == name)
            .map(|(ordinal, tensor)| (ordinal - 1, tensor.file_offset, tensor.byte_size))
    }

    #[cfg(feature = "runtime")]
    pub(crate) fn weight_hashes(&self) -> [&'static str; 2] {
        PINNED_PAYLOADS.map(|(_, hash)| hash)
    }

    #[cfg(all(feature = "runtime", windows))]
    pub(crate) fn verify_pinned_weights(
        &self,
        hash: impl Fn(usize) -> io::Result<String> + Sync,
    ) -> io::Result<()> {
        self.verify_pinned_sizes()?;
        std::thread::scope(|scope| {
            let second = scope.spawn(|| Self::check_pinned_sha(1, hash(1)?));
            let first = hash(0).and_then(|sha| Self::check_pinned_sha(0, sha));
            let second = second
                .join()
                .map_err(|_| io::Error::other("GGUF verification worker panicked"))?;
            first.and(second)
        })
    }

    #[cfg(all(feature = "runtime", windows))]
    fn verify_pinned_sizes(&self) -> io::Result<()> {
        for (index, (map, (length, _))) in self.maps.iter().zip(PINNED_PAYLOADS).enumerate() {
            if map.len() as u64 != length {
                return Err(invalid(format!(
                    "shard {}: pinned payload length mismatch",
                    index + 1
                )));
            }
        }
        Ok(())
    }

    #[cfg(all(feature = "runtime", windows))]
    fn check_pinned_sha(index: usize, actual: String) -> io::Result<()> {
        if actual != PINNED_PAYLOADS[index].1 {
            return Err(invalid(format!(
                "shard {}: pinned payload SHA-256 mismatch",
                index + 1
            )));
        }
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<(&Tensor, &[u8])> {
        let (shard, tensor) = self
            .model
            .tensors()
            .find(|(_, tensor)| tensor.name == name)?;
        let start = usize::try_from(tensor.file_offset).ok()?;
        let end = start.checked_add(usize::try_from(tensor.byte_size).ok()?)?;
        Some((tensor, self.maps[shard - 1].get(start..end)?))
    }
}

impl Shard {
    fn open(path: &Path) -> io::Result<Self> {
        let open = || {
            let mut options = File::options();
            options.read(true);
            // Allow other readers while holding the file open for weight views.
            #[cfg(windows)]
            options.share_mode(1); // FILE_SHARE_READ
            let file = options.open(path)?;
            let metadata = file.metadata()?;
            if !metadata.is_file() {
                return Err(invalid("expected a regular GGUF file"));
            }
            let file_len = metadata.len();
            let directory = Directory::parse(&file, file_len)?;
            Ok(Self {
                file,
                file_len,
                directory,
            })
        };
        open().map_err(|err: io::Error| context(path.display(), err))
    }

    fn check_header(&self, index: usize) -> io::Result<()> {
        let (bytes, expected) = PINNED_HEADERS[index];
        let ordinal = index + 1;
        if self.directory.data_start != bytes {
            return Err(invalid(format!(
                "shard {ordinal}: expected a {bytes}-byte aligned GGUF header, found {} bytes",
                self.directory.data_start
            )));
        }
        let mut file = &self.file;
        file.seek(SeekFrom::Start(0))?;
        let mut hasher = Sha256::new();
        let read = io::copy(&mut file.take(bytes), &mut hasher)?;
        if read != bytes {
            return Err(invalid(format!("shard {ordinal}: truncated GGUF header")));
        }
        let actual = format!("{:x}", hasher.finalize());
        if actual != expected {
            return Err(invalid(format!(
                "shard {ordinal}: aligned GGUF header SHA-256 mismatch (expected {expected}, found {actual})"
            )));
        }
        Ok(())
    }
}

fn validate_pair(first: &Directory, second: &Directory) -> io::Result<()> {
    for (ordinal, directory) in [first, second].into_iter().enumerate() {
        let split = ordinal + 1;
        if directory.ordinal != Some(ordinal as u16) {
            return Err(invalid(format!(
                "shard {split}: missing or mismatched split.no"
            )));
        }
        if directory.shard_count != Some(2) {
            return Err(invalid(format!("shard {split}: split.count must be 2")));
        }
        if directory.split_tensor_count != Some(TOTAL_TENSORS as i32) {
            return Err(invalid(format!(
                "shard {split}: split.tensors.count must be {TOTAL_TENSORS}"
            )));
        }
    }
    if first.architecture.as_deref() != Some("qwen4exp") {
        return Err(invalid("shard 1: general.architecture must be qwen4exp"));
    }
    if first.tensors.len() != TOTAL_TENSORS - 1 || second.tensors.len() != 1 {
        return Err(invalid(
            "Qwen4 must contain 911 transformer entries and one PLE entry",
        ));
    }
    if first.tensors.iter().any(|tensor| tensor.name == PLE_NAME) {
        return Err(invalid(format!("shard 1: duplicate {PLE_NAME}")));
    }
    let ple = &second.tensors[0];
    if ple.name != PLE_NAME || ple.kind != GgmlType::Iq4Nl || ple.dimensions != [128, 160_003_584] {
        return Err(invalid(format!(
            "shard 2: expected {PLE_NAME} with IQ4_NL [128, 160003584]"
        )));
    }
    for (name, kind) in [
        ("output.weight", GgmlType::Q8_0),
        ("token_embd.weight", GgmlType::Q5K),
    ] {
        let tensor = first.tensors.iter().find(|tensor| tensor.name == name);
        if !tensor.is_some_and(|tensor| tensor.dimensions == [2048, 248_320] && tensor.kind == kind)
        {
            return Err(invalid(format!(
                "shard 1: expected {name} with type {kind:?} and shape [2048, 248320]"
            )));
        }
    }
    Ok(())
}

impl Directory {
    fn parse(input: impl Read + Seek, file_len: u64) -> io::Result<Self> {
        let mut reader = Reader {
            input: BufReader::new(input),
            pos: 0,
            limit: file_len.min(MAX_DIRECTORY_BYTES),
        };
        if reader.read::<4>()? != *b"GGUF" || reader.u32()? != 3 {
            return Err(invalid("expected little-endian GGUF version 3"));
        }
        let tensor_count = reader.u64()?;
        let metadata_count = reader.u64()?;
        // The directory is bounded before allocating or iterating over untrusted counts.
        if tensor_count > TOTAL_TENSORS as u64 || metadata_count > u64::from(u16::MAX) {
            return Err(invalid(
                "GGUF directory entry count exceeds the Qwen4 loader limit",
            ));
        }
        let mut directory = Self {
            architecture: None,
            ordinal: None,
            shard_count: None,
            split_tensor_count: None,
            data_start: 0,
            tensors: Vec::with_capacity(tensor_count as usize),
            tokenizer: TokenizerOffsets::default(),
        };
        let mut keys = HashSet::new();
        let mut alignment = 32;
        for _ in 0..metadata_count {
            let key = reader.name(u64::from(u16::MAX))?;
            let mut read_field = || -> io::Result<()> {
                let kind = reader.u32()?;
                match key.as_str() {
                    "general.architecture" => {
                        expect_kind(kind, 8)?;
                        directory.architecture = Some(reader.name(64)?);
                    }
                    "general.alignment" => {
                        expect_kind(kind, 4)?;
                        alignment = u64::from(reader.u32()?);
                        if !alignment.is_power_of_two() || alignment < 8 {
                            return Err(invalid(
                                "alignment must be a power of two of at least 8 bytes",
                            ));
                        }
                    }
                    "split.no" | "split.count" => {
                        expect_kind(kind, 2)?;
                        let value = Some(u16::from_le_bytes(reader.read()?));
                        if key == "split.no" {
                            directory.ordinal = value;
                        } else {
                            directory.shard_count = value;
                        }
                    }
                    "split.tensors.count" => {
                        expect_kind(kind, 5)?;
                        directory.split_tensor_count = Some(i32::from_le_bytes(reader.read()?));
                    }
                    "tokenizer.ggml.tokens" | "tokenizer.ggml.token_type" => {
                        expect_kind(kind, 9)?;
                        let offset = Some(reader.pos);
                        if key == "tokenizer.ggml.tokens" {
                            directory.tokenizer.tokens = offset;
                        } else {
                            directory.tokenizer.types = offset;
                        }
                        reader.skip_value(kind)?;
                    }
                    "tokenizer.chat_template" => {
                        expect_kind(kind, 8)?;
                        directory.tokenizer.template = Some(reader.pos);
                        reader.skip_value(kind)?;
                    }
                    _ => reader.skip_value(kind)?,
                }
                Ok(())
            };
            read_field().map_err(|err| context(&key, err))?;
            if !keys.insert(key.clone()) {
                return Err(invalid(format!("duplicate metadata key {key}")));
            }
        }
        let mut names = HashSet::new();
        for _ in 0..tensor_count {
            let name = reader.name(64)?;
            if !names.insert(name.clone()) {
                return Err(invalid(format!("duplicate tensor {name}")));
            }
            directory.tensors.push(
                reader
                    .tensor(&name, alignment)
                    .map_err(|err| context(&name, err))?,
            );
        }
        let data_start = (reader.pos + alignment - 1) & !(alignment - 1);
        directory.data_start = data_start;
        for tensor in &mut directory.tensors {
            let offset = data_start.checked_add(tensor.file_offset);
            let range = offset
                .and_then(|start| start.checked_add(tensor.byte_size).map(|end| (start, end)));
            let (start, end) =
                range.ok_or_else(|| invalid(format!("{}: byte range overflow", tensor.name)))?;
            if end > file_len {
                return Err(invalid(format!(
                    "{}: byte range {start}..{end} exceeds file length {file_len}",
                    tensor.name
                )));
            }
            tensor.file_offset = start;
        }
        let mut by_offset: Vec<_> = directory.tensors.iter().collect();
        by_offset.sort_unstable_by_key(|tensor| tensor.file_offset);
        for pair in by_offset.windows(2) {
            if pair[0].file_offset + pair[0].byte_size > pair[1].file_offset {
                return Err(invalid(format!(
                    "{} and {}: overlapping tensor ranges",
                    pair[0].name, pair[1].name
                )));
            }
        }
        Ok(directory)
    }
}

struct Reader<R> {
    input: BufReader<R>,
    pos: u64,
    limit: u64,
}

impl<R: Read + Seek> Reader<R> {
    fn advance(&mut self, length: u64) -> io::Result<()> {
        if length > self.limit - self.pos {
            return Err(invalid("read exceeds file or GGUF directory limit"));
        }
        self.pos += length;
        Ok(())
    }

    fn read<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        self.advance(N as u64)?;
        let mut bytes = [0; N];
        self.input.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.read()?))
    }

    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.read()?))
    }

    fn skip(&mut self, length: u64) -> io::Result<()> {
        self.advance(length)?;
        self.input.seek_relative(length as i64)
    }

    fn name(&mut self, limit: u64) -> io::Result<String> {
        let length = self.u64()?;
        if length == 0 || length > limit {
            return Err(invalid(format!("invalid GGUF identifier length {length}")));
        }
        let bytes = self.bytes(length)?;
        if !bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.'))
        {
            return Err(invalid("invalid character in GGUF identifier"));
        }
        String::from_utf8(bytes).map_err(|_| invalid("invalid UTF-8 in GGUF identifier"))
    }

    fn bytes(&mut self, length: u64) -> io::Result<Vec<u8>> {
        self.advance(length)?;
        let mut bytes = vec![0; length as usize];
        self.input.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn string(&mut self) -> io::Result<String> {
        let length = self.u64()?;
        String::from_utf8(self.bytes(length)?).map_err(|_| invalid("invalid UTF-8 in GGUF string"))
    }

    fn vocab_array(&mut self, expected_element: u32) -> io::Result<()> {
        expect_kind(self.u32()?, expected_element)?;
        let count = self.u64()?;
        if count != QWEN4_VOCAB_SIZE {
            return Err(invalid(format!(
                "incorrect Qwen4 vocabulary length {count}"
            )));
        }
        Ok(())
    }

    fn skip_value(&mut self, kind: u32) -> io::Result<()> {
        match kind {
            7 => self.boolean(),
            8 => {
                let length = self.u64()?;
                self.skip(length)
            }
            9 => {
                let element = self.u32()?;
                let count = self.u64()?;
                let remaining = self.limit - self.pos;
                match element {
                    7 if count <= remaining => {
                        for _ in 0..count {
                            self.boolean()?;
                        }
                        Ok(())
                    }
                    8 if count <= remaining / 8 => {
                        for _ in 0..count {
                            let length = self.u64()?;
                            self.skip(length)?;
                        }
                        Ok(())
                    }
                    7..=9 => Err(invalid("invalid metadata array kind or length")),
                    _ => {
                        let width = scalar_width(element)?;
                        let length = count
                            .checked_mul(width)
                            .ok_or_else(|| invalid("metadata array size overflow"))?;
                        self.skip(length)
                    }
                }
            }
            _ => self.skip(scalar_width(kind)?),
        }
    }

    fn boolean(&mut self) -> io::Result<()> {
        if self.read::<1>()?[0] > 1 {
            return Err(invalid("metadata boolean must be 0 or 1"));
        }
        Ok(())
    }

    fn tensor(&mut self, name: &str, alignment: u64) -> io::Result<Tensor> {
        let rank = self.u32()?;
        if !(1..=4).contains(&rank) {
            return Err(invalid(format!("unsupported tensor rank {rank}")));
        }
        let dimensions = (0..rank)
            .map(|_| self.u64())
            .collect::<io::Result<Vec<_>>>()?;
        if dimensions.contains(&0) {
            return Err(invalid("zero tensor extent"));
        }
        let kind = GgmlType::from_id(self.u32()?)?;
        let (elements, bytes) = kind.block_layout();
        if !dimensions[0].is_multiple_of(elements) {
            return Err(invalid(format!(
                "first extent {} must be a multiple of block size {elements}",
                dimensions[0]
            )));
        }
        let byte_size = dimensions[1..]
            .iter()
            .try_fold(dimensions[0] / elements, |rows, extent| {
                rows.checked_mul(*extent)
            })
            .and_then(|blocks| blocks.checked_mul(bytes))
            .ok_or_else(|| invalid("tensor size overflow"))?;
        let file_offset = self.u64()?;
        if !file_offset.is_multiple_of(alignment) {
            return Err(invalid(format!(
                "tensor offset {file_offset} violates alignment {alignment}"
            )));
        }
        Ok(Tensor {
            name: name.into(),
            dimensions,
            kind,
            file_offset,
            byte_size,
        })
    }
}

fn scalar_width(kind: u32) -> io::Result<u64> {
    match kind {
        0 | 1 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        10..=12 => Ok(8),
        _ => Err(invalid(format!("unknown GGUF metadata type {kind}"))),
    }
}

fn expect_kind(actual: u32, expected: u32) -> io::Result<()> {
    if actual != expected {
        return Err(invalid(format!(
            "metadata type {actual}, expected {expected}"
        )));
    }
    Ok(())
}

fn invalid(detail: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, detail.into())
}

fn context(label: impl std::fmt::Display, error: io::Error) -> io::Error {
    io::Error::new(error.kind(), format!("{label}: {error}"))
}

#[cfg(test)]
#[path = "gguf/tests.rs"]
mod tests;
