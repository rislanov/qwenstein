use super::{Session, ffi, status};
use serde_json::{Map, Value, json};
use std::io;

pub(in crate::runtime) const PHASES: [&str; 11] = [
    "embed", "ple", "hc", "gdn", "qsa", "router", "moe_gpu", "moe_wait", "merge", "head",
    "host_gap",
];

impl Session<'_> {
    pub(in crate::runtime) fn profile_enable(&mut self, active: bool) -> io::Result<()> {
        status(
            unsafe { ffi::qw_profile_enable(self.context.0.as_ptr(), i32::from(active)) },
            "set phase profiling",
        )
    }

    pub(in crate::runtime) fn profile_read(
        &mut self,
        expected: usize,
    ) -> io::Result<Map<String, Value>> {
        let mut values = [0.0f64; PHASES.len()];
        let mut count = 0;
        status(
            unsafe {
                ffi::qw_profile_read(
                    self.context.0.as_ptr(),
                    values.as_mut_ptr(),
                    values.len() as i32,
                    &mut count,
                )
            },
            "read phase profiling",
        )?;
        if count as usize != expected || values.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(io::Error::other("incomplete phase profiling samples"));
        }
        Ok(PHASES
            .into_iter()
            .zip(values)
            .map(|(k, v)| (k.into(), json!(v)))
            .collect())
    }
}
