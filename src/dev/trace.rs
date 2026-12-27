use serde_json::{Value, json};
use std::{
    collections::{HashMap, hash_map::Entry},
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Kind {
    Embedding,
    PleResidual,
    MixerAttn,
    MixerAttnInject,
    MixerFfn,
    MixerFfnInject,
    AttnOut,
    AttnResid,
    RoutingIds,
    RoutingWeights,
    FfnOut,
    Resid,
    Visibility,
    HeadInput,
    Logits,
}

impl Kind {
    const ALL: [Self; 15] = {
        use Kind::*;
        [
            Embedding,
            PleResidual,
            MixerAttn,
            MixerAttnInject,
            MixerFfn,
            MixerFfnInject,
            AttnOut,
            AttnResid,
            RoutingIds,
            RoutingWeights,
            FfnOut,
            Resid,
            Visibility,
            HeadInput,
            Logits,
        ]
    };

    fn name(self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
            Self::PleResidual => "ple_residual",
            Self::MixerAttn => "mixer_attn",
            Self::MixerAttnInject => "mixer_attn_inject",
            Self::MixerFfn => "mixer_ffn",
            Self::MixerFfnInject => "mixer_ffn_inject",
            Self::AttnOut => "attn_out",
            Self::AttnResid => "attn_resid",
            Self::RoutingIds => "routing_ids",
            Self::RoutingWeights => "routing_weights",
            Self::FfnOut => "ffn_out",
            Self::Resid => "resid",
            Self::Visibility => "visibility",
            Self::HeadInput => "head_input",
            Self::Logits => "logits",
        }
    }

    fn dtype(self) -> &'static str {
        match self {
            Self::RoutingIds | Self::Visibility => "u32",
            _ => "f32",
        }
    }
}

fn filename(layer: Option<u32>) -> String {
    layer.map_or_else(|| "global.bin".to_owned(), |n| format!("layer_{n}.bin"))
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

struct Output {
    file: BufWriter<File>,
    offset: u64,
}

/// Writes C.1 raw payloads and publishes the manifest after flushing all files.
pub struct Capture {
    dir: PathBuf,
    files: HashMap<Option<u32>, Output>,
    manifest: BufWriter<File>,
    first: bool,
}

impl Capture {
    pub fn create(dir: &Path) -> io::Result<Self> {
        fs::create_dir(dir)?;
        let mut manifest = BufWriter::new(File::create(dir.join("manifest.tmp"))?);
        manifest.write_all(b"[\n")?;
        Ok(Self {
            dir: dir.to_owned(),
            files: HashMap::new(),
            manifest,
            first: true,
        })
    }

    pub fn floats(
        &mut self,
        pos: u32,
        layer: Option<u32>,
        kind: Kind,
        data: &[f32],
    ) -> io::Result<()> {
        self.record(pos, layer, kind, "f32", bytes(data))
    }

    pub fn u32s(
        &mut self,
        pos: u32,
        layer: Option<u32>,
        kind: Kind,
        data: &[u32],
    ) -> io::Result<()> {
        self.record(pos, layer, kind, "u32", bytes(data))
    }

    fn record(
        &mut self,
        pos: u32,
        layer: Option<u32>,
        kind: Kind,
        dtype: &str,
        data: &[u8],
    ) -> io::Result<()> {
        if dtype != kind.dtype() {
            return Err(invalid("trace kind and dtype disagree"));
        }
        let name = filename(layer);
        let output = match self.files.entry(layer) {
            Entry::Occupied(file) => file.into_mut(),
            Entry::Vacant(file) => file.insert(Output {
                file: BufWriter::with_capacity(256 * 1024, File::create(self.dir.join(&name))?),
                offset: 0,
            }),
        };
        output.file.write_all(data)?;
        if !self.first {
            self.manifest.write_all(b",\n")?;
        }
        self.first = false;
        serde_json::to_writer(
            &mut self.manifest,
            &json!({
                "pos": pos, "layer": layer, "kind": kind.name(), "file": name,
                "offset": output.offset, "count": data.len() / 4, "dtype": dtype,
            }),
        )?;
        output.offset += data.len() as u64;
        Ok(())
    }

    pub fn finish(mut self) -> io::Result<()> {
        for output in self.files.values_mut() {
            output.file.flush()?;
        }
        self.manifest.write_all(b"\n]\n")?;
        self.manifest.flush()?;
        drop(self.manifest);
        fs::rename(
            self.dir.join("manifest.tmp"),
            self.dir.join("manifest.json"),
        )
    }
}

#[cfg(target_endian = "little")]
fn bytes<T>(slice: &[T]) -> &[u8] {
    // The callers pass only initialized f32 and u32 slices with no padding.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast(), size_of_val(slice)) }
}

#[derive(Clone, Copy)]
struct Span {
    offset: u64,
    count: usize,
}

pub struct Trace {
    dir: PathBuf,
    entries: HashMap<(u32, Option<u32>, Kind), Span>,
}

impl Trace {
    pub fn open(dir: &Path) -> io::Result<Self> {
        let rows: Vec<Value> =
            serde_json::from_reader(BufReader::new(File::open(dir.join("manifest.json"))?))?;
        let mut entries = HashMap::with_capacity(rows.len());
        let mut file_sizes = HashMap::new();
        for row in rows {
            let integer = |key: &str| {
                row[key]
                    .as_u64()
                    .ok_or_else(|| invalid("invalid trace integer"))
            };
            let pos = u32::try_from(integer("pos")?).map_err(io::Error::other)?;
            let layer = if row.get("layer").is_some_and(Value::is_null) {
                None
            } else {
                Some(u32::try_from(integer("layer")?).map_err(io::Error::other)?)
            };
            let kind = Kind::ALL
                .into_iter()
                .find(|kind| row["kind"].as_str() == Some(kind.name()))
                .ok_or_else(|| invalid("unknown trace kind"))?;
            let name = filename(layer);
            if row["file"].as_str() != Some(&name) || row["dtype"].as_str() != Some(kind.dtype()) {
                return Err(invalid("invalid trace file or dtype"));
            }
            let size = match file_sizes.entry(layer) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => *entry.insert(fs::metadata(dir.join(&name))?.len()),
            };
            let offset = integer("offset")?;
            let count = integer("count")?.try_into().map_err(io::Error::other)?;
            if count > 248_320
                || offset % 4 != 0
                || offset
                    .checked_add(count as u64 * 4)
                    .is_none_or(|end| end > size)
            {
                return Err(invalid("trace span outside payload"));
            }
            if entries
                .insert((pos, layer, kind), Span { offset, count })
                .is_some()
            {
                return Err(invalid("duplicate trace record"));
            }
        }
        Ok(Self {
            dir: dir.to_owned(),
            entries,
        })
    }

    pub fn floats(&self, pos: u32, layer: Option<u32>, kind: Kind) -> io::Result<Vec<f32>> {
        Ok(self
            .read(pos, layer, kind, "f32")?
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
            .collect())
    }

    pub fn u32s(&self, pos: u32, layer: Option<u32>, kind: Kind) -> io::Result<Vec<u32>> {
        Ok(self
            .read(pos, layer, kind, "u32")?
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect())
    }

    fn read(&self, pos: u32, layer: Option<u32>, kind: Kind, dtype: &str) -> io::Result<Vec<u8>> {
        if kind.dtype() != dtype {
            return Err(invalid("trace kind and dtype disagree"));
        }
        let span = self
            .entries
            .get(&(pos, layer, kind))
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "missing trace record"))?;
        let mut file = File::open(self.dir.join(filename(layer)))?;
        let mut bytes = vec![0; span.count * 4];
        file.seek(SeekFrom::Start(span.offset))?;
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}
