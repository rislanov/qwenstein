use super::{Directory, Model, Shard};
use std::fs::{self, File};
use std::io::{self, Cursor, Write};
use std::path::PathBuf;

fn parse_directory(bytes: &[u8]) -> io::Result<Vec<(u64, u64)>> {
    Ok(Directory::parse(Cursor::new(bytes), bytes.len() as u64)?
        .tensors
        .iter()
        .map(|tensor| (tensor.file_offset, tensor.byte_size))
        .collect())
}

fn header(tensors: u64, metadata: u64) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(tensors.to_le_bytes());
    bytes.extend(metadata.to_le_bytes());
    bytes
}

fn string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend((value.len() as u64).to_le_bytes());
    bytes.extend(value.as_bytes());
}

fn tensor(bytes: &mut Vec<u8>, name: &str, dims: &[u64], kind: u32, offset: u64) {
    string(bytes, name);
    bytes.extend((dims.len() as u32).to_le_bytes());
    for dim in dims {
        bytes.extend(dim.to_le_bytes());
    }
    bytes.extend(kind.to_le_bytes());
    bytes.extend(offset.to_le_bytes());
}

#[test]
fn computes_absolute_ranges_in_directory_order() {
    let mut bytes = header(2, 1);
    string(&mut bytes, "general.alignment");
    bytes.extend(4u32.to_le_bytes());
    bytes.extend(64u32.to_le_bytes());
    tensor(&mut bytes, "head", &[5], 0, 192);
    tensor(&mut bytes, "expert", &[256, 1], 12, 0);
    bytes.resize(404, 0);

    assert_eq!(parse_directory(&bytes).unwrap(), [(384, 20), (192, 144)]);
}

#[test]
fn rejects_invalid_tensor_descriptors() {
    for (dims, kind, offset, problem) in [
        (vec![255, 2], 12, 0, "block"),
        (vec![256, u64::MAX], 12, 0, "overflow"),
        (vec![0], 0, 0, "extent"),
        (vec![1; 5], 0, 0, "rank"),
        (vec![4], 17, 0, "type"),
        (vec![4], 0, 1, "alignment"),
        (vec![4], 0, 192, "file"),
        (vec![4], 0, u64::MAX - 31, "overflow"),
    ] {
        let mut bytes = header(1, 0);
        tensor(&mut bytes, "invalid.weight", &dims, kind, offset);
        bytes.resize(256, 0);
        let error = parse_directory(&bytes).unwrap_err().to_string();
        assert!(
            error.contains("invalid.weight") && error.contains(problem),
            "{error}"
        );
    }
}

#[test]
fn rejects_duplicates_and_overlapping_ranges() {
    for (name, problem) in [("weight", "duplicate"), ("other", "overlap")] {
        let mut bytes = header(2, 0);
        tensor(&mut bytes, "weight", &[64], 8, 0);
        tensor(&mut bytes, name, &[4], 0, 32);
        bytes.resize(224, 0);
        assert!(
            parse_directory(&bytes)
                .unwrap_err()
                .to_string()
                .contains(problem)
        );
    }
}

#[test]
fn rejects_duplicate_metadata_keys_and_oversized_arrays() {
    let mut bytes = header(0, 2);
    for _ in 0..2 {
        string(&mut bytes, "test.key");
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(42u32.to_le_bytes());
    }
    let error = parse_directory(&bytes).unwrap_err().to_string();
    assert!(error.contains("test.key") && error.contains("duplicate"));

    let mut bytes = header(0, 1);
    string(&mut bytes, "test.array");
    bytes.extend(9u32.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(u64::MAX.to_le_bytes());
    let error = parse_directory(&bytes).unwrap_err().to_string();
    assert!(error.contains("test.array") && error.contains("array"));
}

#[test]
fn rejects_shape_compatible_fabricated_directory() {
    fn split(ordinal: u16, count: u64, additional_metadata: u64) -> Vec<u8> {
        let mut bytes = header(count, 3 + additional_metadata);
        for (key, value) in [("split.no", ordinal), ("split.count", 2)] {
            string(&mut bytes, key);
            bytes.extend(2u32.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
        string(&mut bytes, "split.tensors.count");
        bytes.extend(5u32.to_le_bytes());
        bytes.extend(912i32.to_le_bytes());
        bytes
    }

    fn write_header(name: &str, bytes: &[u8], file_len: u64) -> (Fixture, Shard) {
        let fixture = Fixture::write(name, bytes);
        let file = File::open(&fixture.0).unwrap();
        // The directory parser takes the logical file size independently of the
        // reader. The fixture writes only its header, saving 35 GB of disk I/O.
        let directory = Directory::parse(&file, file_len).unwrap();
        (
            fixture,
            Shard {
                file,
                file_len,
                directory,
            },
        )
    }

    let mut first = split(0, 911, 2);
    string(&mut first, "general.architecture");
    first.extend(8u32.to_le_bytes());
    string(&mut first, "qwen4exp");
    string(&mut first, "test.padding");
    first.extend(8u32.to_le_bytes());
    let mut descriptors = vec![];
    tensor(&mut descriptors, "output.weight", &[2048, 248320], 8, 0);
    tensor(
        &mut descriptors,
        "token_embd.weight",
        &[2048, 248320],
        13,
        540_344_320,
    );
    for index in 0..909u64 {
        tensor(
            &mut descriptors,
            &format!("filler.{index}"),
            &[1],
            0,
            889_978_880 + index * 32,
        );
    }
    let padding = 11_006_560 - first.len() - 8 - descriptors.len();
    first.extend((padding as u64).to_le_bytes());
    first.resize(11_006_560 - descriptors.len(), 0);
    first.extend(descriptors);

    let mut second = split(1, 1, 0);
    tensor(
        &mut second,
        "per_layer_token_embd.weight",
        &[128, 160_003_584],
        20,
        0,
    );
    second.resize(192, 0);
    let (_first_file, first) = write_header("phony", &first, 23_664_328_800);
    let (_second_file, second) = write_header("sibling", &second, 11_520_258_240);
    let Err(error) = Model::from_shards([first, second]) else {
        panic!("accepted the fabricated model directory");
    };
    assert!(error.to_string().contains("shard 1") && error.to_string().contains("SHA-256"));
}

struct Fixture(PathBuf);

impl Fixture {
    fn write(name: &str, bytes: &[u8]) -> Self {
        let path =
            std::env::temp_dir().join(format!("qwenstein-gguf-{}-{name}.bin", std::process::id()));
        let mut file = File::create_new(&path).unwrap();
        let fixture = Self(path);
        file.write_all(bytes).unwrap();
        fixture
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn mapped_views_borrow_only_the_selected_payload_range() {
    fn write_fixture(name: &str, payload: [u8; 4]) -> Fixture {
        let mut bytes = header(1, 0);
        tensor(&mut bytes, name, &[1], 0, 0);
        bytes.resize(64, 0);
        bytes.extend(payload);
        bytes.extend([0xff; 28]);
        Fixture::write(name, &bytes)
    }
    let first = write_fixture("first", [1, 2, 3, 4]);
    let second = write_fixture("second", [5, 6, 7, 8]);
    let model = Model {
        shards: [
            Shard::open(&first.0).unwrap(),
            Shard::open(&second.0).unwrap(),
        ],
    };
    // SAFETY: The fixtures are closed for writes and live longer than the maps.
    let weights = unsafe { model.map_weights().unwrap() };
    assert_eq!(weights.get("first").unwrap().1, [1, 2, 3, 4]);
    assert_eq!(weights.get("second").unwrap().1, [5, 6, 7, 8]);
    assert!(weights.get("missing").is_none());
}
