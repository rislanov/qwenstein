use std::{
    ffi::{OsString, c_void},
    fs::File,
    io,
    os::windows::{
        ffi::{OsStrExt, OsStringExt},
        fs::{MetadataExt, OpenOptionsExt},
        io::{AsRawHandle, FromRawHandle},
    },
    path::{Path, PathBuf},
    ptr::{self, NonNull},
};

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_READWRITE: u32 = 0x04;
const GENERIC_READ: u32 = 0x8000_0000;
const FILE_SHARE_READ: u32 = 1;
pub(super) const OPEN_REPARSE_POINT: u32 = 0x0020_0000;
const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
const FILE_ID_INFO: u32 = 18;

#[repr(C)]
#[derive(Default, PartialEq)]
struct FileId {
    volume: u64,
    id: [u8; 16],
}

// MS-FSCC reserves zero and all ones for unavailable or non-unique file IDs.
fn usable_file_id<const N: usize>(id: [u8; N]) -> bool {
    id != [0; N] && id != [u8::MAX; N]
}

#[repr(C)]
#[derive(Default)]
struct ByHandleFileInformation {
    attributes: u32,
    created: [u32; 2],
    accessed: [u32; 2],
    written: [u32; 2],
    volume: u32,
    size_high: u32,
    size_low: u32,
    links: u32,
    index_high: u32,
    index_low: u32,
}

#[repr(C)]
#[derive(Default)]
struct BasicInfo {
    created: i64,
    accessed: i64,
    written: i64,
    changed: i64,
    attributes: u32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetVolumeInformationByHandleW(
        handle: *mut c_void,
        name: *mut u16,
        name_len: u32,
        serial: *mut u32,
        component: *mut u32,
        flags: *mut u32,
        filesystem: *mut u16,
        len: u32,
    ) -> i32;
    fn SetFileInformationByHandle(
        handle: *mut c_void,
        class: u32,
        info: *const c_void,
        len: u32,
    ) -> i32;
    fn GetSystemTimeAsFileTime(time: *mut u64);
    fn VirtualAlloc(address: *mut c_void, bytes: usize, flags: u32, access: u32) -> *mut c_void;
    fn VirtualFree(address: *mut c_void, bytes: usize, flags: u32) -> i32;
    fn ReOpenFile(handle: *mut c_void, access: u32, share: u32, flags: u32) -> *mut c_void;
    fn GetFinalPathNameByHandleW(handle: *mut c_void, path: *mut u16, len: u32, flags: u32) -> u32;
    fn GetFileInformationByHandle(handle: *mut c_void, info: *mut ByHandleFileInformation) -> i32;
    fn GetFileInformationByHandleEx(
        handle: *mut c_void,
        class: u32,
        info: *mut c_void,
        len: u32,
    ) -> i32;
}

pub(super) struct Region(Option<NonNull<u8>>);

// A Region owns an independent allocation. Users must coordinate mutable pointer access.
unsafe impl Send for Region {}
unsafe impl Sync for Region {}

impl Region {
    pub(super) fn plain(bytes: usize) -> io::Result<Self> {
        let pointer = unsafe {
            VirtualAlloc(
                ptr::null_mut(),
                bytes,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        NonNull::new(pointer.cast())
            .map(|ptr| Self(Some(ptr)))
            .ok_or_else(io::Error::last_os_error)
    }

    pub(super) fn as_ptr(&self) -> *mut u8 {
        self.0.unwrap().as_ptr()
    }

    pub(super) fn leak(&mut self) {
        self.0 = None;
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        if let Some(pointer) = self.0 {
            unsafe { VirtualFree(pointer.as_ptr().cast(), 0, MEM_RELEASE) };
        }
    }
}

pub(super) fn direct_read_handle(file: &File) -> io::Result<File> {
    // Reopen the exact object guarded by the model, preserving read-only sharing.
    let handle = unsafe {
        ReOpenFile(
            file.as_raw_handle(),
            GENERIC_READ,
            FILE_SHARE_READ,
            FILE_FLAG_NO_BUFFERING,
        )
    };
    if handle.addr() == usize::MAX {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { File::from_raw_handle(handle) })
}

fn file_id(file: &File) -> io::Result<FileId> {
    let handle = file.as_raw_handle();
    let mut info = FileId::default();
    if unsafe {
        GetFileInformationByHandleEx(
            handle,
            FILE_ID_INFO,
            (&mut info as *mut FileId).cast(),
            size_of::<FileId>() as u32,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(info)
}

pub(super) fn file_time_now() -> u64 {
    let mut time = 0;
    unsafe { GetSystemTimeAsFileTime(&mut time) };
    time
}

pub(super) fn file_identity(file: &File) -> io::Result<serde_json::Value> {
    let handle = file.as_raw_handle();
    let info = file_id(file)?;
    let mut path = vec![0; 32768];
    let len = unsafe { GetFinalPathNameByHandleW(handle, path.as_mut_ptr(), path.len() as u32, 0) }
        as usize;
    if len == 0 || len >= path.len() {
        return Err(io::Error::last_os_error());
    }
    let path = PathBuf::from(OsString::from_wide(&path[..len]));
    let mut basic = BasicInfo::default();
    let mut fs = [0u16; 32];
    if unsafe {
        GetFileInformationByHandleEx(
            handle,
            0,
            ptr::from_mut(&mut basic).cast(),
            size_of::<BasicInfo>() as u32,
        )
    } == 0
        || unsafe {
            GetVolumeInformationByHandleW(
                handle,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                fs.as_mut_ptr(),
                fs.len() as u32,
            )
        } == 0
    {
        return Err(io::Error::last_os_error());
    }
    if basic.changed <= 0
        || !usable_file_id(info.id)
        || !fs.starts_with(&[78, 84, 70, 83, 0])
        || !matches!(path.components().next(),Some(std::path::Component::Prefix(p)) if matches!(p.kind(),std::path::Prefix::VerbatimDisk(_)))
    {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "verification cache requires local NTFS file identity",
        ));
    }
    let metadata = file.metadata()?;
    Ok(serde_json::json!({
        "path": path,
        "size": metadata.file_size(),
        "mtime_100ns": metadata.last_write_time(),
        "change_100ns":basic.changed,
        "volume": info.volume,
        "file_id": info.id,
    }))
}

#[repr(C)]
#[derive(Default)]
struct StandardInfo {
    allocated: i64,
    length: i64,
    links: u32,
    deleting: u8,
    directory: u8,
}

pub(super) fn check_part(file: &File) -> io::Result<()> {
    let mut info = StandardInfo::default();
    if unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            1,
            ptr::from_mut(&mut info).cast(),
            size_of::<StandardInfo>() as u32,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    if info.links != 1 || info.directory != 0 || file.metadata()?.file_attributes() & 0x400 != 0 {
        return Err(io::Error::other("unsafe linked or reparse GGUF part"));
    }
    Ok(())
}

pub(super) fn open_part(path: &Path) -> io::Result<File> {
    const DELETE: u32 = 0x10000;
    {
        let writer = File::options()
            .write(true)
            .share_mode(0)
            .custom_flags(OPEN_REPARSE_POINT)
            .open(path)?;
        check_part(&writer)?;
        writer.sync_all()?;
    }
    let guard = File::options()
        .access_mode(GENERIC_READ | DELETE)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(OPEN_REPARSE_POINT | FILE_FLAG_NO_BUFFERING)
        .open(path)?;
    check_part(&guard)?;
    Ok(guard)
}

// Compare both live handles after the rename. A FAT file index can change
// during a rename and must never serve as a persistent cache identity.
fn legacy_id(file: &File) -> io::Result<(u32, u64)> {
    let mut info = ByHandleFileInformation::default();
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let index = (u64::from(info.index_high) << 32) | u64::from(info.index_low);
    if !usable_file_id(index.to_le_bytes()) {
        return Err(io::Error::other("missing GGUF file index"));
    }
    Ok((info.volume, index))
}

fn same_promoted_file(
    file: &File,
    named: &File,
    lookup: impl Fn(&File) -> io::Result<FileId>,
) -> io::Result<bool> {
    let query = |f: &File| match lookup(f) {
        Ok(id) => Ok(usable_file_id(id.id).then_some(id)),
        // Invalid function, unsupported class, invalid parameter or unimplemented API.
        Err(e) if matches!(e.raw_os_error(), Some(1 | 50 | 87 | 120)) => Ok(None),
        Err(e) => Err(e),
    };
    match (query(file)?, query(named)?) {
        (Some(a), Some(b)) => Ok(a == b),
        (None, None) => Ok(legacy_id(file)? == legacy_id(named)?),
        _ => Ok(false),
    }
}

pub(super) fn promote(file: &File, destination: &Path) -> io::Result<()> {
    promote_with(file, destination, file_id)
}

fn promote_with(
    file: &File,
    destination: &Path,
    lookup: impl Fn(&File) -> io::Result<FileId>,
) -> io::Result<()> {
    check_part(file)?;
    // FILE_RENAME_INFO on x64: flags=0 (no replacement), null root,
    // byte count at offset 16, followed by the absolute UTF-16 name.
    let name: Vec<u16> = std::path::absolute(destination)?
        .as_os_str()
        .encode_wide()
        .collect();
    let bytes = name.len() * 2;
    // SetFileInformationByHandle needs a trailing NUL even when FileNameLength
    // exactly fills the allocation. The byte count excludes that terminator.
    let mut data = vec![0u64; (20 + bytes + size_of::<u16>()).div_ceil(8)];
    let base = data.as_mut_ptr().cast::<u8>();
    unsafe {
        base.add(16).cast::<u32>().write(bytes as u32);
        ptr::copy_nonoverlapping(name.as_ptr(), base.add(20).cast(), name.len());
        if SetFileInformationByHandle(
            file.as_raw_handle(),
            3,
            base.cast(),
            (data.len() * 8) as u32,
        ) == 0
        {
            return Err(io::Error::last_os_error());
        }
    }
    let named = File::options()
        .access_mode(0x80)
        .share_mode(7)
        .open(destination)?;
    if !same_promoted_file(file, &named, lookup)? {
        return Err(io::Error::other("GGUF destination changed"));
    }
    Ok(())
}

#[test]
fn promotion_without_file_id_info() {
    assert!(!usable_file_id(0u64.to_le_bytes()));
    assert!(!usable_file_id(u64::MAX.to_le_bytes()));
    assert!(usable_file_id((u64::MAX - 1).to_le_bytes()));
    assert!(usable_file_id((u128::MAX - 1).to_le_bytes()));
    let dir = std::env::temp_dir().join(format!("gguf-legacy-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let part = dir.join("test.part");
    let dest = dir.join("test");
    let other = dir.join("other");
    std::fs::write(&part, b"abc").unwrap();
    std::fs::write(&other, b"abc").unwrap();
    let held = open_part(&part).unwrap();
    let unsupported = |_: &File| Err(io::Error::from_raw_os_error(87));
    promote_with(&held, &dest, unsupported).unwrap();
    let different = File::open(&other).unwrap();
    assert!(!same_promoted_file(&held, &different, unsupported).unwrap());
    assert!(!same_promoted_file(&held, &different, file_id).unwrap());
    for byte in [0, u8::MAX] {
        let unavailable = |_: &File| {
            Ok(FileId {
                volume: 1,
                id: [byte; 16],
            })
        };
        assert!(same_promoted_file(&held, &held, unavailable).unwrap());
        assert!(!same_promoted_file(&held, &different, unavailable).unwrap());
    }
    let named = File::options()
        .access_mode(0x80)
        .share_mode(7)
        .open(&dest)
        .unwrap();
    let mixed = |f: &File| {
        if std::ptr::eq(f, &held) {
            unsupported(f)
        } else {
            Ok(FileId {
                volume: 1,
                id: [1; 16],
            })
        }
    };
    assert!(!same_promoted_file(&held, &named, mixed).unwrap());
    drop(named);
    let denied = |_: &File| Err(io::Error::from_raw_os_error(5));
    assert_eq!(
        same_promoted_file(&held, &different, denied)
            .unwrap_err()
            .raw_os_error(),
        Some(5)
    );
    drop(different);
    drop(held);
    assert_eq!(std::fs::read(&dest).unwrap(), b"abc");
    std::fs::remove_dir_all(dir).unwrap();
}
