use std::{
    fs::{File, OpenOptions},
    io::{self, Seek, SeekFrom, Write},
    path::Path,
};

pub(super) const ROUTE_BYTES: usize = 40 * 8;
const HEADER_BYTES: u64 = 8;
const RECORD_BYTES: usize = 1 + ROUTE_BYTES;

pub(super) struct RouteLog {
    file: File,
    committed: u32,
}

impl RouteLog {
    pub(super) fn open(path: &Path) -> io::Result<Self> {
        let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
        file.write_all(b"QWRT\0\0\0\0")?;
        Ok(Self { file, committed: 0 })
    }

    pub(super) fn record(&mut self, decode: bool, ids: &[u8; ROUTE_BYTES]) -> io::Result<()> {
        let next = self
            .committed
            .checked_add(1)
            .ok_or_else(|| io::Error::other("route log has reached its token limit"))?;
        let mut record = [0u8; RECORD_BYTES];
        record[0] = u8::from(decode);
        record[1..].copy_from_slice(ids);
        let offset = HEADER_BYTES + u64::from(self.committed) * RECORD_BYTES as u64;
        self.file.seek(SeekFrom::Start(offset))?;
        self.file.write_all(&record)?;
        // Serving harnesses can stop the process after the final response.
        // Publish the count for each complete record while the file is open.
        self.publish_count(next)
    }

    pub(super) fn count(&self) -> u32 {
        self.committed
    }

    pub(super) fn rewind(&mut self, count: u32) -> io::Result<()> {
        debug_assert!(count <= self.committed);
        self.file
            .set_len(HEADER_BYTES + u64::from(count) * RECORD_BYTES as u64)?;
        self.publish_count(count)
    }

    fn publish_count(&mut self, count: u32) -> io::Result<()> {
        self.file.seek(SeekFrom::Start(4))?;
        self.file.write_all(&count.to_le_bytes())?;
        self.committed = count;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        time::{SystemTime, UNIX_EPOCH},
    };

    #[test]
    fn publishes_complete_prefill_and_decode_records_while_open() {
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "qwenstein-routes-{}-{suffix}.bin",
            std::process::id()
        ));
        let mut log = RouteLog::open(&path).unwrap();
        let ids = std::array::from_fn(|i| (i % 256) as u8);
        log.record(false, &ids).unwrap();
        log.record(true, &ids).unwrap();
        drop(log);
        let mut bytes = fs::read(&path).unwrap();
        assert_eq!(&bytes[..8], b"QWRT\x02\0\0\0");
        assert_eq!(bytes.len(), 8 + RECORD_BYTES * 2);
        assert_eq!(bytes[8], 0);
        assert_eq!(bytes[8 + RECORD_BYTES], 1);
        assert_eq!(&bytes[9..9 + ROUTE_BYTES], &ids);
        assert_eq!(&bytes[9 + RECORD_BYTES..], &ids);

        let control = super::super::Placement::control();
        let rate = control.modeled_hits(&bytes, u64::MAX).unwrap();
        bytes[..4].copy_from_slice(b"QV2R");
        assert_eq!(control.modeled_hits(&bytes, u64::MAX).unwrap(), rate);
        bytes[3] = b'X';
        assert!(control.modeled_hits(&bytes, u64::MAX).is_err());
        fs::remove_file(&path).unwrap();
    }
}
