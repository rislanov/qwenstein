use std::{
    ffi::{OsString, c_void},
    fs::File,
    io,
    os::windows::{
        ffi::OsStringExt,
        fs::MetadataExt,
        io::{AsRawHandle, FromRawHandle},
    },
    path::PathBuf,
    ptr::{self, NonNull},
};

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_READWRITE: u32 = 0x04;
const GENERIC_READ: u32 = 0x8000_0000;
const FILE_SHARE_READ: u32 = 1;
const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
const FILE_ID_INFO: u32 = 18;

#[repr(C)]
#[derive(Default)]
struct FileId {
    volume: u64,
    id: [u8; 16],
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
    fn VirtualAlloc(address: *mut c_void, bytes: usize, flags: u32, access: u32) -> *mut c_void;
    fn VirtualFree(address: *mut c_void, bytes: usize, flags: u32) -> i32;
    fn ReOpenFile(handle: *mut c_void, access: u32, share: u32, flags: u32) -> *mut c_void;
    fn GetFinalPathNameByHandleW(handle: *mut c_void, path: *mut u16, len: u32, flags: u32) -> u32;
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

pub(super) fn file_identity(file: &File) -> io::Result<serde_json::Value> {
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
        || info.id == [0; 16]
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
