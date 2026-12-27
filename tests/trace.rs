#![cfg(feature = "runtime")]

use qwenstein::runtime::trace::{Capture, Kind, Trace};
use std::{fs, time::SystemTime};

#[test]
fn trace_roundtrip() {
    let stamp = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("qwenstein-trace-{}-{stamp}", std::process::id()));
    let mut capture = Capture::create(&dir).unwrap();
    capture
        .floats(0, None, Kind::Embedding, &[1.0, -0.0])
        .unwrap();
    capture
        .u32s(0, Some(3), Kind::Visibility, &[0, 4, 19])
        .unwrap();
    capture.floats(0, Some(3), Kind::Resid, &[0.5]).unwrap();
    capture.finish().unwrap();

    let trace = Trace::open(&dir).unwrap();
    let embedding = trace.floats(0, None, Kind::Embedding).unwrap();
    assert_eq!(
        embedding.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        [0x3f800000, 0x80000000]
    );
    assert_eq!(
        trace.u32s(0, Some(3), Kind::Visibility).unwrap(),
        [0, 4, 19]
    );
    assert_eq!(trace.floats(0, Some(3), Kind::Resid).unwrap(), [0.5]);
    assert!(trace.floats(1, Some(3), Kind::Resid).is_err());
    assert!(trace.floats(0, Some(3), Kind::Visibility).is_err());

    for file in ["global.bin", "layer_3.bin", "manifest.json"] {
        fs::remove_file(dir.join(file)).unwrap();
    }
    fs::remove_dir(dir).unwrap();
}
