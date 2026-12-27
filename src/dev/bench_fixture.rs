use serde_json::Value;
use std::{fs, io, path::Path};

pub const CAPACITY: usize = 4096;
pub const PROMPT: usize = 3584;
pub const COLD: usize = 64;
pub const WARM: usize = 16;

pub struct Fixture {
    pub prompt_ids: Vec<u32>,
    pub cold_output_ids: Vec<u32>,
    pub warm_suffix_ids: Vec<u32>,
    pub warm_output_ids: Vec<u32>,
}

impl Fixture {
    pub fn read(path: &Path) -> io::Result<Self> {
        let doc: Value = serde_json::from_slice(&fs::read(path)?)?;
        let fixture = Self {
            prompt_ids: serde_json::from_value(doc["prompt_ids"].clone())?,
            cold_output_ids: serde_json::from_value(doc["cold_output_ids"].clone())?,
            warm_suffix_ids: serde_json::from_value(doc["warm_suffix_ids"].clone())?,
            warm_output_ids: serde_json::from_value(doc["warm_output_ids"].clone())?,
        };
        if fixture.prompt_ids.len() != PROMPT
            || fixture.cold_output_ids.len() != COLD
            || fixture.warm_suffix_ids.len() != 15
            || fixture.warm_output_ids.len() != WARM
            || fixture
                .prompt_ids
                .iter()
                .chain(&fixture.cold_output_ids)
                .chain(&fixture.warm_suffix_ids)
                .chain(&fixture.warm_output_ids)
                .any(|&id| id >= 248_320)
        {
            return Err(io::Error::other("invalid frozen 4K replay fixture"));
        }
        Ok(fixture)
    }
}
