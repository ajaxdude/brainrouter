use serde::{Deserialize, Serialize};

/// Incoming chat completion request (OpenAI-compatible)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    /// Pass-through for unknown fields to downstream providers
    #[serde(flatten)]
    pub extra: serde_json::Value,
}

/// Chat message in the conversation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Every other field the client sent (e.g. `reasoning_content` on an
    /// assistant tool-call turn, which DeepSeek-family thinking models need
    /// back for the rest of the tool loop). Forwarded verbatim.
    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// SSE streaming response chunk
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
}

/// Individual choice in a streaming chunk
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: ChunkDelta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

/// Delta content in a streaming chunk
#[derive(Debug, Clone, Serialize, Deserialize)]
#[derive(Default)]
pub struct ChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DeepSeek-family thinking models need the assistant's `reasoning_content`
    /// back on tool-call turns; dropping it mid tool loop makes them print the
    /// next call as text with empty arguments.
    #[test]
    fn unknown_message_fields_round_trip_to_the_upstream_body() {
        let body = serde_json::json!({
            "model": "cloud",
            "messages": [
                {"role": "user", "content": "list files"},
                {"role": "assistant", "content": null,
                 "reasoning_content": "I should call ls.",
                 "tool_calls": [{"id": "c1", "type": "function",
                                 "function": {"name": "ls", "arguments": "{\"path\":\".\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "a.rs"}
            ]
        });
        let request: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        let wire = serde_json::to_value(&request).unwrap();
        let assistant = &wire["messages"][1];
        assert_eq!(assistant["reasoning_content"], "I should call ls.");
        assert_eq!(assistant["tool_calls"], body["messages"][1]["tool_calls"]);
        assert_eq!(wire["messages"][2]["tool_call_id"], "c1");
        assert!(serde_json::to_value(&request.messages[0]).unwrap().get("extra").is_none());
    }
}
