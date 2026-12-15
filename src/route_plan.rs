//! Offline cloud chat route check (`brainrouter route-plan`): the dial order
//! the daemon would plan for a cloud selector, from the config, provider
//! registry and budget ledger files alone. It plans with the dispatch planner
//! itself ([`crate::router::plan_cloud_chat`]), dials nothing, reads no
//! credentials and writes nothing.

use crate::providers::{CloudTarget, PoolQuery, ProviderKind, ProviderStore};
use crate::router::{plan_cloud_chat, PlanOutcome, PlanStep};
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::Path;

pub const SCHEMA: &str = "brainrouter.route-plan/1";

/// One input file as read: its path and contents (`None` = absent).
pub struct Input<'a> {
    pub path: &'a Path,
    pub text: Option<&'a str>,
}

/// The request features that steer a pool pick.
#[derive(Default)]
pub struct Request {
    pub needs_tools: bool,
    pub approx_tokens: u64,
}

/// The report for bare `cloud` on ordinary (non-review) proxy chat, and
/// whether the plan is complete: the provider registry is present, no boot
/// migration would rewrite the config, the chain is active, and the primary
/// and every chain member resolve to a target the daemon would dial (not
/// refused by a stop-mode budget). Errors never echo input values.
///
/// shortcut: breaker state is not modelled (a freshly started daemon has every
/// breaker closed); explicit selectors and review traffic are refused here.
pub fn report(config: Input, providers: Input, ledger: Input, selector: &str, request: &Request) -> Result<(Value, bool)> {
    if selector != "cloud" {
        bail!("route-plan checks the bare `cloud` selector only");
    }
    let withheld = |input: &Input| anyhow!("{} does not parse or validate (details withheld so no secret is printed)", input.path.display());
    let Some(config_text) = config.text else { bail!("config file {} is missing", config.path.display()) };
    let pending = crate::migration::pending_config_migrations(config.path).map_err(|_| withheld(&config))?;
    if !pending.is_empty() {
        // The daemon would rewrite this config before parsing it: nothing to plan yet.
        let value = json!({
            "schema": SCHEMA,
            "version": env!("CARGO_PKG_VERSION"),
            "selector": selector,
            "inputs": { "config": file_json(&config), "providers": file_json(&providers), "budget_ledger": file_json(&ledger) },
            "pending_migrations": pending,
            "pending_provider_migration": pending.contains(&crate::migration::PHASE_V2_P6),
            "dial_order": [],
            "complete": false,
        });
        return Ok((value, false));
    }
    let mut parsed: crate::config::BrainrouterConfig = serde_yaml::from_str(config_text).map_err(|_| withheld(&config))?;
    crate::config::validate(&mut parsed, config.path).map_err(|_| withheld(&config))?;
    let records = ProviderStore::from_text(providers.path.to_path_buf(), providers.text).map_err(|_| withheld(&providers))?.snapshot();
    let mut ids: Vec<&str> = records.iter().map(|record| record.id.as_str()).collect();
    ids.sort_unstable();
    if ids.windows(2).any(|pair| pair[0] == pair[1]) {
        bail!("{} lists a provider id twice; dispatch and this report could disagree", providers.path.display());
    }
    let budget = crate::provider_budget::ProviderBudget::from_text(ledger.path.to_path_buf(), ledger.text).map_err(|_| withheld(&ledger))?;
    let mut over_budget: Vec<String> = budget.stop_excluded(&records).into_iter().collect();
    over_budget.sort();
    let query = PoolQuery {
        approx_tokens: request.approx_tokens,
        needs_tools: request.needs_tools,
        tier: None,
        over_budget: over_budget.iter().cloned().collect(),
        never: Vec::new(),
    };
    let steps = plan_cloud_chat(&records, None, &parsed.cloud.fallback_chain, &query, None, None);
    // Dispatch refuses a stop-mode provider over budget before dialing it.
    let refused = |step: &PlanStep| {
        step.target.as_ref().is_some_and(|target| {
            records
                .iter()
                .find(|record| record.id == target.provider_id)
                .is_some_and(|record| budget.stop_exhausted(&record.id, record.monthly_budget_usd, record.budget_mode))
        })
    };
    let dials = |step: &PlanStep| step.outcome == PlanOutcome::Planned && !refused(step);
    let chain_active = parsed.cloud.is_active();
    // A base URL with userinfo, a query or a fragment dials somewhere other
    // than it reads (dispatch appends the endpoint path to the raw string).
    let clean = |step: &PlanStep| {
        step.target.as_ref().is_some_and(|target| {
            clean_url(&target.base_url).is_some() && safe_id(&target.provider_id).is_some() && safe_id(&target.model).is_some()
        })
    };
    let complete = providers.text.is_some() && chain_active && steps.iter().all(|step| dials(step) && clean(step));
    let dial_order: Vec<Value> = steps
        .iter()
        .filter(|step| dials(step))
        .filter_map(|step| step.target.as_ref())
        .enumerate()
        .map(|(hop, target)| {
            let mut value = target_json(target);
            value["hop"] = json!(hop);
            value
        })
        .collect();
    let step = |step: &PlanStep, index: Option<usize>| {
        let mut value = step_json(step, index);
        if step.outcome == PlanOutcome::Planned && refused(step) {
            value["outcome"] = json!("over_budget");
        }
        value
    };
    let (primary, chain) = steps.split_first().expect("the primary is always planned");
    let value = json!({
        "schema": SCHEMA,
        "version": env!("CARGO_PKG_VERSION"),
        "selector": selector,
        "inputs": {
            "config": file_json(&config),
            "providers": file_json(&providers),
            "budget_ledger": file_json(&ledger),
        },
        "pending_migrations": [],
        "pending_provider_migration": false,
        "chain_active": chain_active,
        "local_fallback": parsed.cloud.local_fallback,
        "pool_query": {
            "needs_tools": request.needs_tools,
            "approx_tokens": request.approx_tokens,
            "over_budget": over_budget.iter().map(|id| safe_selector(id)).collect::<Vec<_>>(),
        },
        "primary": step(primary, None),
        "chain": chain.iter().enumerate().map(|(index, member)| step(member, Some(index))).collect::<Vec<_>>(),
        "dial_order": dial_order,
        "complete": complete,
    });
    Ok((value, complete))
}

fn file_json(input: &Input) -> Value {
    json!({
        "path": input.path.display().to_string(),
        "present": input.text.is_some(),
        "sha256": input.text.map(|text| format!("{:x}", Sha256::digest(text.as_bytes()))),
    })
}

fn step_json(step: &PlanStep, index: Option<usize>) -> Value {
    // The primary as the request names it; chain members as written in config.
    let selector = match index {
        Some(_) => json!(step.selector.as_deref().map(safe_selector)),
        None => json!("cloud"),
    };
    let mut value = json!({
        "selector": selector,
        "outcome": step.outcome,
        "target": step.target.as_ref().map(target_json),
    });
    if let Some(index) = index {
        value["index"] = json!(index);
    }
    value
}

/// A selector, provider or model id as configured, unless it could carry a
/// URL or secret (`None`, printed as `invalid`).
fn safe_id(id: &str) -> Option<&str> {
    let plain = !id.is_empty()
        && !id.contains("://")
        && id.chars().all(|c| c.is_ascii_graphic() && !matches!(c, '?' | '#' | '@'));
    plain.then_some(id)
}

fn safe_selector(selector: &str) -> &str {
    safe_id(selector).unwrap_or("invalid")
}

fn target_json(target: &CloudTarget) -> Value {
    json!({
        "provider": safe_selector(&target.provider_id),
        "model": safe_selector(&target.model),
        "kind": kind_name(target.kind),
        "base_url": clean_url(&target.base_url).unwrap_or_else(|| "invalid".to_string()),
        "lan_peer": target.lan_peer,
    })
}

fn kind_name(kind: ProviderKind) -> Value {
    serde_json::to_value(kind).unwrap_or(Value::Null)
}

/// The base URL when it is a plain http(s) URL without userinfo, query,
/// fragment or any space/control byte (dispatch appends its endpoint to the
/// raw string, so the parsed form must be the raw form); `None` otherwise
/// (printed as `invalid`).
fn clean_url(raw: &str) -> Option<String> {
    let url = url::Url::parse(raw).ok()?;
    let plain = matches!(url.scheme(), "http" | "https")
        && url.username().is_empty()
        && url.password().is_none()
        && url.query().is_none()
        && url.fragment().is_none()
        && raw.chars().all(|c| c.is_ascii_graphic() && !matches!(c, '?' | '#' | '@'));
    plain.then(|| raw.to_string())
}
