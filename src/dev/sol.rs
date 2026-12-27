use super::{placement::pool, plan::BLOCKS};
use serde_json::{Map, Value, json};

pub(super) fn report(
    resident: [u32; BLOCKS],
    context: usize,
    k: usize,
    measurements: &Map<String, Value>,
) -> (Value, Value, Value) {
    let traffic: Value = serde_json::from_str(include_str!("../../tools/sol_traffic.json"))
        .expect("valid bundled SOL traffic model");
    let state = &traffic["state_bytes_per_token"];
    let reference = &traffic["reference"];
    let gpu = reference["gpu_gb_s"].as_f64().unwrap() * 1e6;
    let cpu = reference["cpu_gb_s"].as_f64().unwrap() * 1e6;
    let mut ms = Map::new();
    let mut ratio = Map::new();
    let mut add = |phase: &str, bytes: f64, bw: f64| {
        let sol = bytes / bw;
        ms.insert(phase.into(), json!(sol));
        if let Some(actual) = measurements.get(phase).and_then(Value::as_f64) {
            if sol > 0.0 {
                ratio.insert(phase.into(), json!(actual / sol));
            }
        }
    };
    for (phase, weight_bytes) in traffic["weight_bytes_per_window"].as_object().unwrap() {
        let mut bytes =
            weight_bytes.as_f64().unwrap() / k as f64 + state[phase].as_f64().unwrap_or_default();
        if phase == "qsa" {
            bytes += (10 * (context.min(2051) * 2 * 2 * 272 + (context / 4) * 128 * 2)) as f64;
        }
        add(phase, bytes, gpu);
    }
    add("merge", state["merge"].as_f64().unwrap(), gpu);
    let mut hit = 0.0;
    let mut miss = 0.0;
    for (layer, count) in resident.into_iter().enumerate() {
        let group = pool(layer);
        let bytes = 8.0
            * traffic["expert_bytes_per_layer_group"][group]
                .as_f64()
                .unwrap();
        hit += bytes * f64::from(count) / 256.0;
        miss += bytes * f64::from(256 - count) / 256.0;
    }
    add("moe_gpu", hit, gpu);
    add("moe_wait", miss, cpu);
    (Value::Object(ms), Value::Object(ratio), reference.clone())
}

#[cfg(test)]
#[test]
fn ratios_identify_the_fixed_bandwidth_reference() {
    let measurements = Map::from_iter([("merge".into(), json!(0.05))]);
    let (times, ratios, reference) = report([0; BLOCKS], 4096, 1, &measurements);
    assert_eq!(reference["source"], "fixed_reference");
    assert_eq!(ratios["merge"], 0.05 / times["merge"].as_f64().unwrap());
    assert!(reference["cpu_gb_s"].as_f64().unwrap() > 0.0);
}
