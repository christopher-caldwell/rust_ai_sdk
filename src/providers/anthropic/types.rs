use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::core::{
    error::SdkError,
    message::{Message, MessagePart, Role, ToolCall},
    provider_policy::{
        ToolChoicePolicy, finish_reason_with_tool_override, tool_choice_policy,
        unknown_finish_reason,
    },
    request::TextRequest,
    result::{ChatResult, TextResult},
    types::{FinishReason, ResponseMetadata, Usage as TokenUsage},
};

#[derive(Debug, Serialize)]
pub(super) struct AnthropicRequest {
    pub model: String,
    pub messages: Vec<AnthropicMessage>,
    pub max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<AnthropicTool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<AnthropicToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_config: Option<AnthropicOutputConfig>,
}

#[derive(Debug, Serialize)]
pub(super) struct AnthropicOutputConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<AnthropicOutputFormat>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
pub(super) enum AnthropicOutputFormat {
    #[serde(rename = "json_schema")]
    JsonSchema { schema: Value },
}

#[derive(Debug, Serialize)]
pub(super) struct AnthropicMessage {
    pub role: String,
    pub content: AnthropicMessageContent,
}

#[derive(Debug, Serialize)]
pub(super) struct AnthropicTool {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
pub(super) enum AnthropicToolChoice {
    #[serde(rename = "auto")]
    Auto,
    #[serde(rename = "tool")]
    Tool { name: String },
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub(super) enum AnthropicMessageContent {
    Text(String),
    Parts(Vec<AnthropicContentPart>),
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
pub(super) enum AnthropicContentPart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    #[serde(rename = "tool_result")]
    ToolResult {
        tool_use_id: String,
        content: String,
    },
}

#[derive(Debug, Deserialize)]
pub(super) struct AnthropicResponse {
    pub id: Option<String>,
    pub model: Option<String>,
    #[serde(default)]
    pub content: Vec<AnthropicContentBlock>,
    pub stop_reason: Option<String>,
    pub usage: Option<AnthropicUsage>,
}

#[derive(Debug, Deserialize)]
pub(super) struct AnthropicContentBlock {
    #[serde(rename = "type")]
    pub block_type: String,
    pub text: Option<String>,
    pub id: Option<String>,
    pub name: Option<String>,
    pub input: Option<Value>,
}

#[derive(Debug, Deserialize, Clone)]
pub(super) struct AnthropicUsage {
    pub input_tokens: Option<u32>,
    pub output_tokens: Option<u32>,
}

#[derive(Debug, Deserialize)]
pub(super) struct AnthropicErrorResponse {
    pub error: AnthropicErrorDetail,
}

#[derive(Debug, Deserialize)]
pub(super) struct AnthropicErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: Option<String>,
}

// ---------------------------------------------------------------------------
// Stream event types — envelope-first, forward-compatible
// ---------------------------------------------------------------------------

/// Minimal envelope used to read the `type` field before full deserialization.
#[cfg(feature = "streaming")]
#[derive(Debug, Deserialize)]
pub(super) struct EventEnvelope {
    #[serde(rename = "type")]
    pub event_type: String,
}

/// `message_start` — carries message metadata and initial usage.
#[cfg(feature = "streaming")]
#[derive(Debug, Deserialize)]
pub(super) struct MessageStartEvent {
    pub message: MessageStartBody,
}

#[cfg(feature = "streaming")]
#[derive(Debug, Deserialize)]
pub(super) struct MessageStartBody {
    pub id: Option<String>,
    pub model: Option<String>,
    pub usage: Option<AnthropicUsage>,
}

/// `content_block_delta` — carries a text (or other) delta.
#[cfg(feature = "streaming")]
#[derive(Debug, Deserialize)]
pub(super) struct ContentBlockDeltaEvent {
    pub index: u32,
    pub delta: ContentDelta,
}

#[cfg(feature = "streaming")]
#[derive(Debug, Deserialize)]
pub(super) struct ContentDelta {
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub partial_json: Option<String>,
}

/// `content_block_start` - carries text or tool-use block metadata.
#[cfg(feature = "streaming")]
#[derive(Debug, Deserialize)]
pub(super) struct ContentBlockStartEvent {
    pub index: u32,
    pub content_block: ContentBlockStart,
}

#[cfg(feature = "streaming")]
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub(super) enum ContentBlockStart {
    #[serde(rename = "text")]
    Text { text: Option<String> },
    #[serde(rename = "tool_use")]
    ToolUse { id: String, name: String },
    #[serde(other)]
    Unknown,
}

/// `content_block_stop` - marks the end of a text or tool-use block.
#[cfg(feature = "streaming")]
#[derive(Debug, Deserialize)]
pub(super) struct ContentBlockStopEvent {
    pub index: u32,
}

/// `message_delta` — carries stop_reason and output usage.
#[cfg(feature = "streaming")]
#[derive(Debug, Deserialize)]
pub(super) struct MessageDeltaEvent {
    pub delta: MessageDeltaBody,
    pub usage: Option<AnthropicUsage>,
}

#[cfg(feature = "streaming")]
#[derive(Debug, Deserialize)]
pub(super) struct MessageDeltaBody {
    pub stop_reason: Option<String>,
}

/// `error` — carries an Anthropic error payload.
#[cfg(feature = "streaming")]
#[derive(Debug, Deserialize)]
pub(super) struct ErrorEvent {
    pub error: AnthropicErrorDetail,
}

pub(super) fn text_request_to_anthropic(
    model: &str,
    request: &TextRequest,
    stream_mode: bool,
) -> AnthropicRequest {
    let mut system_strings = Vec::new();
    let mut messages = Vec::new();

    for msg in &request.messages {
        match msg.role {
            Role::System => system_strings.push(system_text(msg)),
            Role::User | Role::Tool => messages.push(AnthropicMessage {
                role: "user".to_string(),
                content: message_content(msg),
            }),
            Role::Assistant => messages.push(AnthropicMessage {
                role: "assistant".to_string(),
                content: message_content(msg),
            }),
        }
    }

    let system = if system_strings.is_empty() {
        None
    } else {
        Some(system_strings.join("\n"))
    };

    let mut tools: Vec<AnthropicTool> = request
        .tools
        .iter()
        .map(|tool| AnthropicTool {
            name: tool.name.clone(),
            description: tool.description.clone(),
            input_schema: tool.input_schema.clone(),
        })
        .collect();

    let tool_choice = match tool_choice_policy(request.tool_choice.as_ref()) {
        ToolChoicePolicy::Default => None,
        ToolChoicePolicy::Auto => Some(AnthropicToolChoice::Auto),
        ToolChoicePolicy::Required { name } => Some(AnthropicToolChoice::Tool {
            name: name.to_string(),
        }),
        ToolChoicePolicy::None => {
            tools.clear();
            None
        }
    };

    AnthropicRequest {
        model: model.to_string(),
        messages,
        max_tokens: request.max_output_tokens.unwrap_or(4096),
        system,
        temperature: request.temperature,
        stream: if stream_mode { Some(true) } else { None },
        tools,
        tool_choice,
        output_config: output_config(request),
    }
}

fn output_config(request: &TextRequest) -> Option<AnthropicOutputConfig> {
    if request.effort.is_none() && request.output_schema.is_none() {
        return None;
    }

    Some(AnthropicOutputConfig {
        effort: request.effort.map(|effort| effort.as_str()),
        format: request.output_schema.as_ref().map(|output_schema| {
            AnthropicOutputFormat::JsonSchema {
                schema: output_schema.schema.clone(),
            }
        }),
    })
}

fn system_text(msg: &Message) -> String {
    msg.effective_parts()
        .iter()
        .filter_map(|part| {
            if let MessagePart::Text(text) = part {
                Some(text.as_str())
            } else {
                None
            }
        })
        .collect::<Vec<_>>()
        .join("")
}

fn message_content(msg: &Message) -> AnthropicMessageContent {
    if let Some(text) = msg.text() {
        return AnthropicMessageContent::Text(text.to_string());
    }

    let parts = msg
        .parts()
        .iter()
        .map(|part| match part {
            MessagePart::Text(text) => AnthropicContentPart::Text { text: text.clone() },
            MessagePart::ToolCall(call) => AnthropicContentPart::ToolUse {
                id: call.id.clone(),
                name: call.name.clone(),
                input: call.input.clone(),
            },
            MessagePart::ToolResult(result) => AnthropicContentPart::ToolResult {
                tool_use_id: result.tool_call_id.clone(),
                content: result.output.as_provider_string(),
            },
        })
        .collect();

    AnthropicMessageContent::Parts(parts)
}

pub(super) fn map_stop_reason(stop_reason: &str) -> FinishReason {
    match stop_reason {
        "end_turn" => FinishReason::Stop,
        "stop_sequence" => FinishReason::Stop,
        "max_tokens" => FinishReason::Length,
        "tool_use" => FinishReason::ToolUse,
        other => FinishReason::Other(other.to_string()),
    }
}

pub(super) fn anthropic_response_to_text_result(
    resp: AnthropicResponse,
) -> Result<TextResult, SdkError> {
    let mut text = String::new();
    for block in resp.content {
        if block.block_type == "text" {
            if let Some(t) = block.text {
                text.push_str(&t);
            }
        }
    }

    let finish_reason = resp
        .stop_reason
        .as_deref()
        .map(map_stop_reason)
        .unwrap_or_else(unknown_finish_reason);

    let usage = resp.usage.map(|u| TokenUsage {
        input_tokens: u.input_tokens,
        output_tokens: u.output_tokens,
        total_tokens: u
            .input_tokens
            .zip(u.output_tokens)
            .and_then(|(input, output)| input.checked_add(output)),
    });

    Ok(TextResult {
        text,
        finish_reason,
        usage,
        response: ResponseMetadata {
            id: resp.id,
            model: resp.model,
        },
    })
}

pub(super) fn anthropic_response_to_chat_result(
    resp: AnthropicResponse,
) -> Result<ChatResult, SdkError> {
    let mut parts = Vec::new();
    for block in &resp.content {
        match block.block_type.as_str() {
            "text" => {
                if let Some(text) = &block.text {
                    if !text.is_empty() {
                        parts.push(MessagePart::Text(text.clone()));
                    }
                }
            }
            "tool_use" => {
                if let (Some(id), Some(name)) = (&block.id, &block.name) {
                    parts.push(MessagePart::ToolCall(ToolCall::new(
                        id.clone(),
                        name.clone(),
                        block.input.clone().unwrap_or(Value::Null),
                    )));
                }
            }
            _ => {}
        }
    }

    let finish_reason = resp.stop_reason.as_deref().map(map_stop_reason);
    let finish_reason = finish_reason_with_tool_override(
        finish_reason,
        parts
            .iter()
            .any(|part| matches!(part, MessagePart::ToolCall(_))),
    );

    let usage = resp.usage.map(|u| TokenUsage {
        input_tokens: u.input_tokens,
        output_tokens: u.output_tokens,
        total_tokens: u
            .input_tokens
            .zip(u.output_tokens)
            .and_then(|(input, output)| input.checked_add(output)),
    });

    Ok(ChatResult {
        parts,
        finish_reason,
        usage,
        response: ResponseMetadata {
            id: resp.id,
            model: resp.model,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::request::Effort;
    use crate::core::tool::{ToolChoice, ToolDefinition};

    #[test]
    fn effort_serializes_as_output_config() {
        for effort in [
            Effort::Low,
            Effort::Medium,
            Effort::High,
            Effort::XHigh,
            Effort::Max,
        ] {
            let request = TextRequest::prompt("hello").with_effort(effort);
            let json =
                serde_json::to_value(text_request_to_anthropic("claude", &request, false)).unwrap();

            assert_eq!(json["output_config"]["effort"], effort.as_str());
        }
    }

    #[test]
    fn output_schema_serializes_as_output_config_format() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "score": { "type": "integer" } },
            "required": ["score"],
            "additionalProperties": false
        });
        let request = TextRequest::prompt("hello").with_output_schema(
            crate::core::request::OutputSchema::new(schema.clone()).with_name("ignored"),
        );
        let json =
            serde_json::to_value(text_request_to_anthropic("claude", &request, false)).unwrap();

        assert_eq!(
            json["output_config"],
            serde_json::json!({ "format": { "type": "json_schema", "schema": schema } })
        );
    }

    #[test]
    fn effort_and_output_schema_share_output_config() {
        let request = TextRequest::prompt("hello")
            .with_effort(Effort::Low)
            .with_output_schema(serde_json::json!({"type": "object"}));
        let json =
            serde_json::to_value(text_request_to_anthropic("claude", &request, false)).unwrap();

        assert_eq!(json["output_config"]["effort"], "low");
        assert_eq!(json["output_config"]["format"]["type"], "json_schema");
    }

    #[test]
    fn request_without_effort_has_no_output_config() {
        let request = TextRequest::prompt("hello");
        let json =
            serde_json::to_value(text_request_to_anthropic("claude", &request, false)).unwrap();

        assert!(json.get("output_config").is_none());
    }

    #[test]
    fn test_map_stop_reason() {
        let cases = [
            ("end_turn", FinishReason::Stop),
            ("stop_sequence", FinishReason::Stop),
            ("max_tokens", FinishReason::Length),
            ("tool_use", FinishReason::ToolUse),
        ];

        for (provider_reason, expected) in cases {
            assert_eq!(map_stop_reason(provider_reason), expected);
        }

        let other = map_stop_reason("unknown_reason");
        match other {
            FinishReason::Other(s) => assert_eq!(s, "unknown_reason"),
            _ => panic!("Expected Other"),
        }
    }

    #[test]
    fn test_anthropic_response_to_text_result_success() {
        let resp = AnthropicResponse {
            id: Some("msg_123".to_string()),
            model: Some("claude-3-5-sonnet".to_string()),
            content: vec![AnthropicContentBlock {
                block_type: "text".to_string(),
                text: Some("Hello world".to_string()),
                id: None,
                name: None,
                input: None,
            }],
            stop_reason: Some("end_turn".to_string()),
            usage: Some(AnthropicUsage {
                input_tokens: Some(10),
                output_tokens: Some(2),
            }),
        };

        let res = anthropic_response_to_text_result(resp).expect("Should succeed");
        assert_eq!(res.text, "Hello world");
        assert!(matches!(res.finish_reason, FinishReason::Stop));
        assert_eq!(res.response.id.as_deref(), Some("msg_123"));
        assert_eq!(res.response.model.as_deref(), Some("claude-3-5-sonnet"));

        let usg = res.usage.expect("Usage expected");
        assert_eq!(usg.input_tokens, Some(10));
        assert_eq!(usg.output_tokens, Some(2));
        assert_eq!(usg.total_tokens, Some(12));
    }

    #[test]
    fn anthropic_usage_does_not_invent_partial_total() {
        let resp = AnthropicResponse {
            id: None,
            model: None,
            content: vec![],
            stop_reason: Some("end_turn".to_string()),
            usage: Some(AnthropicUsage {
                input_tokens: Some(10),
                output_tokens: None,
            }),
        };

        let result = anthropic_response_to_text_result(resp).unwrap();

        assert_eq!(result.usage.unwrap().total_tokens, None);
    }

    #[test]
    fn test_tool_def_serialization() {
        let req = TextRequest::prompt("hello").with_tools(vec![ToolDefinition::new(
            "get_weather",
            "Get weather",
            serde_json::json!({"type": "object"}),
        )]);

        let body = text_request_to_anthropic("claude", &req, false);
        let json = serde_json::to_value(&body).unwrap();
        assert_eq!(json["tools"][0]["name"], "get_weather");
        assert_eq!(json["tools"][0]["input_schema"]["type"], "object");
    }

    #[test]
    fn request_maps_tool_choice_policy() {
        let auto = TextRequest::prompt("x")
            .with_tools(vec![ToolDefinition::new(
                "get_weather",
                "Get weather",
                serde_json::json!({"type": "object"}),
            )])
            .with_tool_choice(ToolChoice::Auto);
        let required = TextRequest::prompt("x")
            .with_tools(vec![ToolDefinition::new(
                "get_weather",
                "Get weather",
                serde_json::json!({"type": "object"}),
            )])
            .with_tool_choice(ToolChoice::Required {
                name: "get_weather".to_string(),
            });
        let none = TextRequest::prompt("x")
            .with_tools(vec![ToolDefinition::new(
                "get_weather",
                "Get weather",
                serde_json::json!({"type": "object"}),
            )])
            .with_tool_choice(ToolChoice::None);

        let auto = serde_json::to_value(text_request_to_anthropic("claude", &auto, false)).unwrap();
        let required =
            serde_json::to_value(text_request_to_anthropic("claude", &required, false)).unwrap();
        let none = serde_json::to_value(text_request_to_anthropic("claude", &none, false)).unwrap();

        assert_eq!(auto["tool_choice"]["type"], "auto");
        assert_eq!(required["tool_choice"]["type"], "tool");
        assert_eq!(required["tool_choice"]["name"], "get_weather");
        assert!(none.get("tool_choice").is_none());
        assert!(none.get("tools").is_none());
    }

    #[test]
    fn test_message_tool_result_to_anthropic() {
        let req = TextRequest {
            messages: vec![Message::tool_result("toolu_1", "sunny")],
            max_output_tokens: None,
            temperature: None,
            tools: vec![],
            tool_choice: None,
            ..TextRequest::default()
        };

        let body = text_request_to_anthropic("claude", &req, false);
        let json = serde_json::to_value(&body.messages[0]).unwrap();
        assert_eq!(json["role"], "user");
        assert_eq!(json["content"][0]["type"], "tool_result");
        assert_eq!(json["content"][0]["tool_use_id"], "toolu_1");
    }

    #[test]
    fn test_message_tool_call_to_anthropic() {
        let req = TextRequest {
            messages: vec![Message::assistant_parts(vec![MessagePart::ToolCall(
                ToolCall::new(
                    "toolu_1",
                    "get_weather",
                    serde_json::json!({"location": "Paris"}),
                ),
            )])],
            max_output_tokens: None,
            temperature: None,
            tools: vec![],
            tool_choice: None,
            ..TextRequest::default()
        };

        let body = text_request_to_anthropic("claude", &req, false);
        let json = serde_json::to_value(&body.messages[0]).unwrap();
        assert_eq!(json["role"], "assistant");
        assert_eq!(json["content"][0]["type"], "tool_use");
        assert_eq!(json["content"][0]["name"], "get_weather");
    }

    #[test]
    fn test_anthropic_response_to_chat_result_with_tool_use() {
        let resp = AnthropicResponse {
            id: Some("msg_1".to_string()),
            model: Some("claude".to_string()),
            content: vec![AnthropicContentBlock {
                block_type: "tool_use".to_string(),
                text: None,
                id: Some("toolu_1".to_string()),
                name: Some("get_weather".to_string()),
                input: Some(serde_json::json!({"location": "Paris"})),
            }],
            stop_reason: Some("end_turn".to_string()),
            usage: None,
        };

        let result = anthropic_response_to_chat_result(resp).unwrap();
        assert!(result.has_tool_calls());
        let calls = result.tool_calls();
        assert_eq!(calls[0].id, "toolu_1");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].input["location"], "Paris");
        assert!(matches!(result.finish_reason, FinishReason::ToolUse));
    }

    #[test]
    fn test_anthropic_response_max_tokens_with_tool_use_reports_length() {
        let resp = AnthropicResponse {
            id: Some("msg_cut".to_string()),
            model: Some("claude".to_string()),
            content: vec![AnthropicContentBlock {
                block_type: "tool_use".to_string(),
                text: None,
                id: Some("toolu_cut".to_string()),
                name: Some("get_weather".to_string()),
                input: Some(serde_json::json!({})),
            }],
            stop_reason: Some("max_tokens".to_string()),
            usage: None,
        };

        let result = anthropic_response_to_chat_result(resp).unwrap();
        assert!(result.has_tool_calls());
        assert_eq!(result.finish_reason, FinishReason::Length);
    }
}
