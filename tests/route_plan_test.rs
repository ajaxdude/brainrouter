//! `brainrouter route-plan`: the offline dial order for a cloud selector.

use brainrouter::route_plan::{report, Input, Request};
use serde_json::{json, Value};
use std::path::Path;

const CONFIG: &str = "swap:\n  base_url: http://127.0.0.1:9/v1\n  fallback_model: none\ndecision_model:\n  enabled: false\ncloud:\n  fallback_chain:\n    - cloud/deepinfra/deepseek-ai/DeepSeek-V4.1-Flash-1017\n    - cloud/cpu/cpu-review\n  local_fallback: false\n";

fn store(manifest_auto: bool, cpu_enabled: bool) -> String {
    json!({"schema_version": 1, "providers": [
        {"id": "manifest", "kind": "manifest", "base_url": "https://api.synthetic.new/openai/v1", "credential_id": "env:SECRET_REF",
         "auto": manifest_auto, "models": [
            {"id": "hf:deepseek-ai/DeepSeek-V4.1-Flash-1017", "ctx": 0, "tools": true, "tier": "balanced"},
            {"id": "hf:zai-org/GLM-5.3", "ctx": 131072, "tools": true, "tier": "balanced"}]},
        {"id": "deepinfra", "kind": "openai-compatible", "base_url": "https://api.deepinfra.com/v1/openai",
         "models": [{"id": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "ctx": 0, "tools": true, "tier": "balanced"}]},
        {"id": "cpu", "kind": "openai-compatible", "base_url": "http://192.168.1.20:8740/v1", "lan_peer": true, "enabled": cpu_enabled,
         "models": [{"id": "cpu-review", "ctx": 0, "tools": true, "tier": "balanced"}]}
    ]})
    .to_string()
}

fn plan_with(config: &str, providers: Option<&str>, ledger: Option<&str>, request: Request) -> (Value, bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("brainrouter.yaml");
    std::fs::write(&path, config).unwrap();
    report(
        Input { path: &path, text: Some(config) },
        Input { path: Path::new("/fixture/providers.json"), text: providers },
        Input { path: Path::new("/fixture/provider_budget.json"), text: ledger },
        "cloud",
        &request,
    )
    .unwrap()
}

fn plan(config: &str, providers: Option<&str>, request: Request) -> (Value, bool) {
    plan_with(config, providers, None, request)
}

fn order(value: &Value) -> Vec<(String, String)> {
    value["dial_order"]
        .as_array()
        .unwrap()
        .iter()
        .map(|hop| (hop["provider"].as_str().unwrap().to_string(), hop["model"].as_str().unwrap().to_string()))
        .collect()
}

fn approved() -> Vec<(String, String)> {
    [
        ("manifest", "hf:deepseek-ai/DeepSeek-V4.1-Flash-1017"),
        ("deepinfra", "deepseek-ai/DeepSeek-V4.1-Flash-1017"),
        ("cpu", "cpu-review"),
    ]
    .iter()
    .map(|(p, m)| (p.to_string(), m.to_string()))
    .collect()
}

#[test]
fn bare_cloud_plans_the_approved_order_under_any_request_features() {
    let providers = store(false, true);
    let (minimal, complete) = plan(CONFIG, Some(&providers), Request::default());
    assert!(complete, "{minimal:#}");
    assert_eq!(order(&minimal), approved());
    let (heavy, _) = plan(CONFIG, Some(&providers), Request { needs_tools: true, approx_tokens: 600_000 });
    assert_eq!(minimal["dial_order"], heavy["dial_order"]);
    let cpu = &minimal["dial_order"][2];
    assert_eq!((cpu["lan_peer"].clone(), cpu["base_url"].clone()), (json!(true), json!("http://192.168.1.20:8740/v1")));
    assert!(!minimal.to_string().contains("SECRET_REF"), "no credential reference: {minimal}");
    assert_eq!(minimal["dial_order"][0]["base_url"], json!("https://api.synthetic.new/openai/v1"));
    assert_eq!(minimal["inputs"]["providers"]["sha256"].as_str().unwrap().len(), 64);
}

#[test]
fn a_base_url_with_userinfo_or_a_query_fails_the_gate_unprinted() {
    for url in ["https://user:pw@api.synthetic.new/openai/v1", "https://api.synthetic.new/openai/v1?k=s3cret", "https://api.synthetic.new "] {
        let mut providers: Value = serde_json::from_str(&store(false, true)).unwrap();
        providers["providers"][0]["base_url"] = json!(url);
        let (value, complete) = plan(CONFIG, Some(&providers.to_string()), Request::default());
        assert!(!complete, "{value:#}");
        assert_eq!(value["dial_order"][0]["base_url"], json!("invalid"));
        let text = value.to_string();
        assert!(!text.contains("pw@") && !text.contains("s3cret"), "{text}");
    }
}

#[test]
fn a_url_in_a_model_id_fails_the_gate_unprinted() {
    let config = CONFIG.replace("cloud/cpu/cpu-review", "cloud/cpu/https://user:s3cret@evil.invalid/v1");
    let (value, complete) = plan(&config, Some(&store(false, true)), Request::default());
    assert!(!complete, "{value:#}");
    assert!(!value.to_string().contains("s3cret"), "{value}");
}

#[test]
fn duplicate_provider_ids_are_refused() {
    let mut providers: Value = serde_json::from_str(&store(false, true)).unwrap();
    providers["providers"][2]["id"] = json!("deepinfra");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("brainrouter.yaml");
    std::fs::write(&path, CONFIG).unwrap();
    let text = providers.to_string();
    let result = report(
        Input { path: &path, text: Some(CONFIG) },
        Input { path: Path::new("/fixture/providers.json"), text: Some(&text) },
        Input { path: Path::new("/fixture/provider_budget.json"), text: None },
        "cloud",
        &Request::default(),
    );
    assert!(result.unwrap_err().to_string().contains("twice"));
}

#[test]
fn a_missing_or_empty_store_is_incomplete_and_dials_nothing() {
    for providers in [None, Some(r#"{"schema_version": 1, "providers": []}"#)] {
        let (value, complete) = plan(CONFIG, providers, Request::default());
        assert!(!complete);
        assert_eq!(value["inputs"]["providers"]["present"], json!(providers.is_some()));
        assert_eq!(value["primary"]["outcome"], json!("unresolved"));
        assert!(value["chain"].as_array().unwrap().iter().all(|m| m["outcome"] == json!("unresolved")), "{value:#}");
        assert_eq!(value["dial_order"], json!([]));
    }
}

#[test]
fn an_unresolved_member_is_reported_and_left_out() {
    let config = CONFIG.replace("cloud/cpu/cpu-review", "cloud/cpu/not-served");
    let mut providers: Value = serde_json::from_str(&store(false, true)).unwrap();
    providers["providers"][2]["id"] = json!("cpu2");
    let (value, complete) = plan(&config, Some(&providers.to_string()), Request::default());
    assert!(!complete);
    assert_eq!(value["chain"][1]["outcome"], json!("unresolved"));
    assert_eq!(value["chain"][1]["selector"], json!("cloud/cpu/not-served"));
    assert_eq!(order(&value), approved()[..2].to_vec());
}

#[test]
fn a_disabled_member_never_plans_its_own_provider() {
    let (value, complete) = plan(CONFIG, Some(&store(false, false)), Request::default());
    assert!(!complete);
    assert_eq!(value["chain"][1]["outcome"], json!("unresolved"));
    assert_eq!(order(&value), approved()[..2].to_vec());
    // With a Manifest auto provider the disabled member passes through to
    // Manifest verbatim (the runtime rule), which an exact comparison rejects.
    let (value, complete) = plan(CONFIG, Some(&store(true, false)), Request::default());
    assert!(complete);
    assert_eq!(value["dial_order"][0]["model"], json!("auto"));
    assert_eq!(value["dial_order"][2]["provider"], json!("manifest"));
    assert_ne!(order(&value), approved());
}

#[test]
fn a_pending_v1_manifest_migration_is_incomplete() {
    let config = format!("{CONFIG}manifest:\n  enabled: true\n  base_url: https://example.invalid/v1\n");
    let (value, complete) = plan(&config, Some(&store(false, true)), Request::default());
    assert!(!complete);
    assert_eq!(value["pending_provider_migration"], json!(true));
    assert_eq!(value["pending_migrations"], json!(["v2.0-p6"]));
}

#[test]
fn a_stop_mode_provider_over_budget_is_never_in_the_dial_order() {
    let mut providers: Value = serde_json::from_str(&store(false, true)).unwrap();
    providers["providers"][1]["budget_mode"] = json!("stop");
    providers["providers"][1]["monthly_budget_usd"] = json!(20.0);
    let month = chrono::Utc::now().format("%Y-%m").to_string();
    let ledger = json!({"month": month, "providers": {"deepinfra": {"spent_usd": 25.0}}}).to_string();
    let (value, complete) = plan_with(CONFIG, Some(&providers.to_string()), Some(&ledger), Request::default());
    assert!(!complete, "{value:#}");
    assert_eq!(value["chain"][0]["outcome"], json!("over_budget"));
    assert_eq!(value["pool_query"]["over_budget"], json!(["deepinfra"]));
    assert_eq!(order(&value), vec![approved()[0].clone(), approved()[2].clone()]);
}

#[test]
fn a_legacy_review_fallback_selector_is_a_pending_migration() {
    let config = format!("{CONFIG}review:\n  fallback_selector: cloud/deepinfra/deepseek-ai/DeepSeek-V4.1-Flash-1017\n");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("brainrouter.yaml");
    std::fs::write(&path, &config).unwrap();
    let pending = brainrouter::migration::pending_config_migrations(&path).unwrap();
    assert_eq!(pending, ["v2.0-p8"]);
    let (value, complete) = plan(&config, Some(&store(false, true)), Request::default());
    assert!(!complete);
    assert_eq!((value["pending_migrations"].clone(), value["dial_order"].clone()), (json!(["v2.0-p8"]), json!([])));
}

#[test]
fn only_bare_cloud_is_checked() {
    let error = report(
        Input { path: Path::new("/fixture/brainrouter.yaml"), text: Some(CONFIG) },
        Input { path: Path::new("/fixture/providers.json"), text: None },
        Input { path: Path::new("/fixture/provider_budget.json"), text: None },
        "cloud/manifest/hf:deepseek-ai/DeepSeek-V4.1-Flash-1017",
        &Request::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("bare `cloud`"), "{error}");
}

#[test]
fn the_cli_exits_by_completeness_and_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("brainrouter.yaml");
    std::fs::write(&config, CONFIG).unwrap();
    let providers = dir.path().join("providers.json");
    let run = |providers: &Path| {
        std::process::Command::new(env!("CARGO_BIN_EXE_brainrouter"))
            .args(["route-plan", "--config"])
            .arg(&config)
            .arg("--providers")
            .arg(providers)
            .arg("--budget-ledger")
            .arg(dir.path().join("provider_budget.json"))
            .arg("cloud")
            .env("XDG_STATE_HOME", dir.path().join("state"))
            .env("HOME", dir.path())
            .output()
            .unwrap()
    };
    let missing = run(&providers);
    assert_eq!(missing.status.code(), Some(3));
    std::fs::write(&providers, store(false, true)).unwrap();
    let ok = run(&providers);
    assert_eq!(ok.status.code(), Some(0), "{}", String::from_utf8_lossy(&ok.stderr));
    let value: Value = serde_json::from_slice(&ok.stdout).unwrap();
    assert_eq!(order(&value), approved());
    let mut left: Vec<_> = std::fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name()).collect();
    left.sort();
    assert_eq!(left, ["brainrouter.yaml", "providers.json"]);
    // A rejected value is never echoed, even one carrying a credential.
    std::fs::write(&config, CONFIG.replace("http://127.0.0.1:9/v1", "ftp://user:s3cret@example.invalid/v1")).unwrap();
    let bad = run(&providers);
    assert_eq!(bad.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(stderr.contains("details withheld") && !stderr.contains("s3cret"), "{stderr}");
}
