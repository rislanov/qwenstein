use std::io;

pub struct HostAvailability {
    pub physical: usize,
}

impl HostAvailability {
    pub fn current() -> io::Result<Self> {
        #[repr(C)]
        #[derive(Default)]
        struct MemoryStatusEx {
            length: u32,
            memory_load: u32,
            total_physical: u64,
            available_physical: u64,
            total_page_file: u64,
            available_page_file: u64,
            total_virtual: u64,
            available_virtual: u64,
            available_extended_virtual: u64,
        }

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
        }

        let mut status = MemoryStatusEx {
            length: size_of::<MemoryStatusEx>() as u32,
            ..MemoryStatusEx::default()
        };
        // SAFETY: the initialized structure has Win32's MEMORYSTATUSEX layout and is writable.
        if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            physical: usize::try_from(status.available_physical)
                .map_err(|_| io::Error::other("available physical memory exceeds usize"))?,
        })
    }
}
