//! The Windows host arena has no offline implementation.
use super::plan::Plan;
use crate::gguf::MappedWeights;
use std::{io, process::abort};

pub(super) const REGISTER_CHUNK: usize = 1 << 30;

pub(super) struct ExpertArena;

impl ExpertArena {
    pub(super) fn read(_: &MappedWeights<'_>, _: &Plan<'_>) -> io::Result<Self> {
        abort()
    }

    pub(super) fn register(&mut self) -> io::Result<()> {
        abort()
    }

    pub(super) fn planes(&self, _: usize, _: usize) -> [&[u8]; 3] {
        abort()
    }

    pub(super) fn all_bytes(&self) -> &[u8] {
        abort()
    }

    pub(super) fn timings(&self) -> serde_json::Value {
        abort()
    }
}
