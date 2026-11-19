// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! OpenLineage-compatible run events appended to a JSONL file. No network.

use crate::util::{iso8601, sha_hex, uuid_from_hex};
use anyhow::Result;
use serde_json::{Value, json};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;

const PRODUCER: &str = "urn:sporewright-reconcile:0.1";
const SCHEMA_URL: &str = "https://openlineage.io/spec/2-0-2/OpenLineage.json#/$defs/RunEvent";

pub struct Lineage {
    file: File,
    namespace: String,
}

pub struct Dataset {
    pub name: String,
    pub rows: Option<i64>,
}

impl Lineage {
    pub fn open(path: &Path, namespace: &str) -> Result<Lineage> {
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        Ok(Lineage {
            file,
            namespace: namespace.to_string(),
        })
    }

    /// `event_type` is START, COMPLETE or FAIL. The run id is stable per
    /// (run row, asset, partition) so START and COMPLETE correlate.
    #[allow(clippy::too_many_arguments)]
    pub fn emit(
        &mut self,
        event_type: &str,
        run_id: i64,
        asset: &str,
        partition: &str,
        inputs: &[Dataset],
        outputs: &[Dataset],
        error: Option<&str>,
        now: i64,
    ) -> Result<()> {
        let rid = uuid_from_hex(&sha_hex(&[&run_id.to_string(), asset, partition]));
        let ds = |d: &Dataset| {
            let mut v = json!({"namespace": self.namespace, "name": d.name});
            if let Some(r) = d.rows {
                v["outputFacets"] = json!({"outputStatistics": {
                    "_producer": PRODUCER, "_schemaURL": "https://openlineage.io/spec/facets/1-0-2/OutputStatisticsOutputDatasetFacet.json",
                    "rowCount": r}});
            }
            v
        };
        let mut run = json!({"runId": rid});
        if let Some(e) = error {
            run["facets"] = json!({"errorMessage": {
                "_producer": PRODUCER, "_schemaURL": "https://openlineage.io/spec/facets/1-0-1/ErrorMessageRunFacet.json",
                "message": e, "programmingLanguage": "n/a"}});
        }
        let ev: Value = json!({
            "eventType": event_type,
            "eventTime": iso8601(now),
            "run": run,
            "job": {"namespace": self.namespace, "name": format!("materialize.{asset}")},
            "inputs": inputs.iter().map(ds).collect::<Vec<_>>(),
            "outputs": outputs.iter().map(ds).collect::<Vec<_>>(),
            "producer": PRODUCER,
            "schemaURL": SCHEMA_URL,
        });
        writeln!(self.file, "{ev}")?;
        Ok(())
    }
}
