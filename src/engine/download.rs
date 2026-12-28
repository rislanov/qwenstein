//! Windows download-model command. Only the compiled lock can select a source.
use super::super::windows::{OPEN_REPARSE_POINT, check_part};
use super::{
    LOCK, PINNED_PAYLOADS, Pins, cache_path, check_contract, download, entries, invalidate, names,
    retry,
};
use crate::transfer;
use std::{
    ffi::OsString,
    fs::{self, File},
    io::{self, Seek, SeekFrom},
    os::windows::fs::{MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
};

pub fn download_model(args: &[OsString]) -> io::Result<PathBuf> {
    let lock = serde_json::from_str(LOCK)?;
    check_contract(&lock)?;
    let files = entries(&lock);
    let default = Path::new(files[0]["path"].as_str().unwrap())
        .parent()
        .unwrap();
    let dir = transfer::directory(args, default)?;
    let paths = names().map(|name| dir.join(name));
    prepare(
        &dir,
        &paths,
        PINNED_PAYLOADS,
        cache_path().as_deref(),
        |i, part, offset| {
            let url = files[i]["url"]
                .as_str()
                .filter(|url| url.starts_with("https://"))
                .ok_or_else(|| io::Error::other("missing pinned HTTPS model URL"))?;
            let size = PINNED_PAYLOADS[i].0;
            eprintln!(
                "GGUF shard {}: downloading from byte {offset} of {size}",
                i + 1
            );
            let mut curl = transfer::command(&transfer::system_curl()?, url, offset);
            transfer::receive(&mut curl, part, offset, size - offset)
        },
    )?;
    Ok(dir)
}

fn exclusive(path: &Path) -> io::Result<File> {
    let file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .share_mode(0)
        .custom_flags(OPEN_REPARSE_POINT)
        .open(path)?;
    check_part(&file)?;
    Ok(file)
}

pub(super) fn prepare(
    dir: &Path,
    paths: &[PathBuf; 2],
    pins: Pins,
    cache: Option<&Path>,
    mut fetch: impl FnMut(usize, &mut File, u64) -> io::Result<()>,
) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    if fs::symlink_metadata(dir)?.file_attributes() & 0x400 != 0 {
        return Err(io::Error::other(
            "choose a model directory without a reparse point",
        ));
    }
    // Cooperate with download-model.ps1. Keep the lock through verification and promotion.
    let _lock = exclusive(&dir.join(".qwenstein-download.lock")).map_err(|e| {
        io::Error::other(format!(
            "cannot lock {} ({e}). Close other downloaders and check directory permissions",
            dir.display()
        ))
    })?;

    // Validate finals before parts so an invalid part cannot mask a stale receipt.
    let mut missing = [false; 2];
    for (i, path) in paths.iter().enumerate() {
        match File::options().read(true).share_mode(1).open(path) {
            Ok(file) => {
                if file.metadata()?.len() != pins[i].0 {
                    invalidate(cache)?;
                    return Err(io::Error::other(format!(
                        "wrong size. Move {} aside and retry",
                        path.display()
                    )));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound && !path.is_symlink() => {
                missing[i] = true
            }
            Err(e) => {
                return Err(io::Error::other(format!(
                    "cannot read {}: {e}",
                    path.display()
                )));
            }
        }
    }

    // Guard both parts before the first request and keep the same handles for writes.
    let mut parts = [None, None];
    for (i, path) in paths.iter().enumerate() {
        if !missing[i] {
            continue;
        }
        let mut part = path.as_os_str().to_owned();
        part.push(".part");
        let part = PathBuf::from(part);
        let file = retry(|| exclusive(&part))
            .map_err(|e| io::Error::other(format!("cannot open {}: {e}", part.display())))?;
        if file.metadata()?.len() > pins[i].0 {
            return Err(io::Error::other(format!(
                "oversized part. Move {} aside and retry",
                part.display()
            )));
        }
        parts[i] = Some((part, file));
    }
    for (i, part) in parts.into_iter().enumerate() {
        let Some((path, mut file)) = part else {
            continue;
        };
        let offset = file.seek(SeekFrom::End(0))?;
        if offset < pins[i].0 {
            fetch(i, &mut file, offset).map_err(|e| {
                io::Error::other(format!(
                    "{e}. Retry download-model to resume {}",
                    path.display()
                ))
            })?;
            if file.metadata()?.len() != pins[i].0 {
                return Err(io::Error::other(format!(
                    "incomplete part: {}",
                    path.display()
                )));
            }
        }
    }
    // All exclusive part handles are closed. Reopen and hash both files under
    // the verifier's read guards, even when neither file needed a transfer.
    download(paths, pins, cache)
}
