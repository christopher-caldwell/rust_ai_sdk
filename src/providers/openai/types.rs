use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::core::{
    error::SdkError,
    message::{Message, MessagePart, Role, ToolCall},
    provider_policy::{
        ToolChoicePolicy, finish_reason_with_tool_override, tool_choice_policy,
        unknown_finish_reason,
    },
    request::{Effort, TextRequest},
    result::{ChatResult, TextResult},
    types::{FinishReason, ResponseMetadata, Usage as TokenUsage},
};

// ---------------------------------------------------------------------------
// Request types
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub(super) struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<OaiTool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<OaiToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<OaiResponseFormat>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
pub(super) enum OaiResponseFormat {
    #[serde(rename = "json_schema")]
    JsonSchema { json_schema: OaiJsonSchema },
}

#[derive(Debug, Serialize)]
pub(super) struct OaiJsonSchema {
    pub name: String,
    pub schema: Value,
    pub strict: bool,
}

#[derive(Debug, Serialize)]
pub(super) struct StreamOptions {
    pub include_usage: bool,
}

#[derive(Debug, Serialize)]
pub(super) struct ChatMessage {
    pub role: String,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OaiToolCallOut>>,
}

#[derive(Debug, Serialize)]
pub(super) struct OaiToolCallOut {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: &'static str,
    pub function: OaiFunctionCallOut,
}

#[derive(Debug, Serialize)]
pub(super) struct OaiFunctionCallOut {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Serialize)]
pub(super) struct OaiTool {
    #[serde(rename = "type")]
    pub tool_type: &'static str,
    pub function: OaiFunctionDef,
}

#[derive(Debug, Serialize)]
pub(super) struct OaiFunctionDef {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub(super) enum OaiToolChoice {
    String(&'static str),
    Function(OaiToolChoiceFunction),
}

#[derive(Debug, Serialize)]
pub(super) struct OaiToolChoiceFunction {
    #[serde(rename = "type")]
    pub choice_type: &'static str,
    pub function: OaiToolChoiceName,
}

#[derive(Debug, Serialize)]
pub(super) struct OaiToolChoiceName {
    pub name: String,
}

// ---------------------------------------------------------------------------
// Response types (non-streaming)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub(super) struct ChatCompletionResponse {
    pub id: Option<String>,
    pub model: Option<String>,
    pub choices: Vec<Choice>,
    pub usage: Option<UsageBody>,
}

#[derive(Debug, Deserialize)]
pub(super) struct Choice {
    pub message: AssistantMessage,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(super) struct AssistantMessage {
    pub content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<OaiToolCallIn>>,
}

#[derive(Debug, Deserialize)]
pub(super) struct OaiToolCallIn {
    pub id: String,
    #[serde(rename = "type")]
    #[allow(dead_code)]
    pub call_type: String,
    pub function: OaiFunctionCallIn,
}

#[derive(Debug, Deserialize)]
pub(super) struct OaiFunctionCallIn {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Deserialize)]
pub(super) struct UsageBody {
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    pub total_tokens: Option<u32>,
}

#[derive(Debug, Deserialize)]
pub(super) struct OpenAiErrorBody {
    pub error: OpenAiErrorDetail,
}

#[derive(Debug, Deserialize)]
pub(super) struct OpenAiErrorDetail {
    pub message: String,
    #[serde(default)]
    pub code: Option<String>,
    #[serde(rename = "type", default)]
    pub error_type: Option<String>,
}

// ---------------------------------------------------------------------------
// Streaming chunk types
// ---------------------------------------------------------------------------

#[cfg(feature = "streaming")]
#[derive(Debug, Deserialize)]
pub(super) struct ChatCompletionChunk {
    pub id: Option<String>,
    pub model: Option<String>,
    #[serde(default)]
    pub choices: Vec<ChunkChoice>,
    pub usage: Option<UsageBody>,
}

#[cfg(feature = "streaming")]
#[derive(Debug, Deserialize)]
pub(super) struct ChunkChoice {
    pub delta: ChunkDelta,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[cfg(feature = "streaming")]
#[derive(Debug, Deserialize, Default)]
pub(super) struct ChunkDelta {
    pub content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<OaiChunkToolCallDelta>>,
}

#[cfg(feature = "streaming")]
#[derive(Debug, Deserialize, Default)]
pub(super) struct OaiChunkToolCallDelta {
    pub index: u32,
    pub id: Option<String>,
    pub function: Option<OaiFunctionDelta>,
}

#[cfg(feature = "streaming")]
#[derive(Debug, Deserialize, Default)]
pub(super) struct OaiFunctionDelta {
    pub name: Option<String>,
    pub arguments: Option<String>,
}

// ---------------------------------------------------------------------------
// Translation functions
// ---------------------------------------------------------------------------

pub(super) fn text_request_to_openai(
    model: &str,
    request: &TextRequest,
    stream_mode: bool,
) -> Result<ChatCompletionRequest, SdkError> {
    let reasoning_effort = request.effort.map(openai_reasoning_effort).transpose()?;

    let tools: Vec<OaiTool> = request
        .tools
        .iter()
        .map(|t| OaiTool {
            tool_type: "function",
            function: OaiFunctionDef {
                name: t.name.clone(),
                description: t.description.clone(),
                parameters: t.input_schema.clone(),
            },
        })
        .collect();

    let tool_choice = match tool_choice_policy(request.tool_choice.as_ref()) {
        ToolChoicePolicy::Default => None,
        ToolChoicePolicy::Auto => Some(OaiToolChoice::String("auto")),
        ToolChoicePolicy::None => Some(OaiToolChoice::String("none")),
        ToolChoicePolicy::Required { name } => {
            Some(OaiToolChoice::Function(OaiToolChoiceFunction {
                choice_type: "function",
                function: OaiToolChoiceName {
                    name: name.to_string(),
                },
            }))
        }
    };

    let uses_completion_tokens = uses_max_completion_tokens(model);

    Ok(ChatCompletionRequest {
        model: model.to_string(),
        messages: request
            .messages
            .iter()
            .flat_map(message_to_chat_messages)
            .collect(),
        max_tokens: if uses_completion_tokens {
            None
        } else {
            request.max_output_tokens
        },
        max_completion_tokens: if uses_completion_tokens {
            request.max_output_tokens
        } else {
            None
        },
        temperature: request.temperature,
        stream: if stream_mode { Some(true) } else { None },
        stream_options: if stream_mode {
            Some(StreamOptions {
                include_usage: true,
            })
        } else {
            None
        },
        tools,
        tool_choice,
        reasoning_effort,
        response_format: request.output_schema.as_ref().map(|output_schema| {
            OaiResponseFormat::JsonSchema {
                json_schema: OaiJsonSchema {
                    name: output_schema
                        .name
                        .clone()
                        .unwrap_or_else(|| DEFAULT_SCHEMA_NAME.to_string()),
                    schema: output_schema.schema.clone(),
                    strict: true,
                },
            }
        }),
    })
}

const DEFAULT_SCHEMA_NAME: &str = "response";

fn openai_reasoning_effort(effort: Effort) -> Result<&'static str, SdkError> {
    match effort {
        Effort::Low | Effort::Medium | Effort::High | Effort::XHigh => Ok(effort.as_str()),
        Effort::Max => Err(SdkError::Validation(
            "OpenAI reasoning_effort has no equivalent for Effort::Max".to_string(),
        )),
    }
}

fn uses_max_completion_tokens(model: &str) -> bool {
    model.starts_with("gpt-5")
        || model.starts_with("o1")
        || model.starts_with("o3")
        || model.starts_with("o4")
}

fn message_to_chat_messages(msg: &Message) -> Vec<ChatMessage> {
    let parts = msg.effective_parts();

    // Check if this is a tool-result message.
    let tool_results: Vec<_> = parts
        .iter()
        .filter_map(|p| {
            if let MessagePart::ToolResult(tr) = p {
                Some(tr)
            } else {
                None
            }
        })
        .collect();

    if !tool_results.is_empty() {
        return tool_results
            .into_iter()
            .map(|tr| ChatMessage {
                role: "tool".to_string(),
                content: Some(tr.output.as_provider_string()),
                tool_call_id: Some(tr.tool_call_id.clone()),
                tool_calls: None,
            })
            .collect();
    }

    // Check if this is an assistant message with tool calls.
    let tool_calls_out: Vec<_> = parts
        .iter()
        .filter_map(|p| {
            if let MessagePart::ToolCall(tc) = p {
                Some(OaiToolCallOut {
                    id: tc.id.clone(),
                    call_type: "function",
                    function: OaiFunctionCallOut {
                        name: tc.name.clone(),
                        arguments: tc.input.to_string(),
                    },
                })
            } else {
                None
            }
        })
        .collect();

    let text_content: Option<String> = {
        let texts: Vec<_> = parts
            .iter()
            .filter_map(|p| {
                if let MessagePart::Text(t) = p {
                    Some(t.as_str())
                } else {
                    None
                }
            })
            .collect();
        if texts.is_empty() {
            None
        } else {
            Some(texts.join(""))
        }
    };

    let role = match msg.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };

    if !tool_calls_out.is_empty() {
        vec![ChatMessage {
            role: role.to_string(),
            content: text_content,
            tool_call_id: None,
            tool_calls: Some(tool_calls_out),
        }]
    } else {
        vec![ChatMessage {
            role: role.to_string(),
            content: text_content,
            tool_call_id: None,
            tool_calls: None,
        }]
    }
}

pub(super) fn map_finish_reason(finish_reason: &str) -> FinishReason {
    match finish_reason {
        "stop" => FinishReason::Stop,
        "length" => FinishReason::Length,
        "content_filter" => FinishReason::ContentFilter,
        "tool_calls" => FinishReason::ToolUse,
        other => FinishReason::Other(other.to_string()),
    }
}

pub(super) fn chat_response_to_text_result(
    resp: ChatCompletionResponse,
) -> Result<TextResult, SdkError> {
    let Some(choice) = resp.choices.first() else {
        return Err(SdkError::api("OpenAI response contained no choices"));
    };

    let text = choice.message.content.clone().unwrap_or_default();
    let finish_reason = choice
        .finish_reason
        .as_deref()
        .map(map_finish_reason)
        .unwrap_or_else(unknown_finish_reason);

    let usage = resp.usage.map(|u| TokenUsage {
        input_tokens: u.prompt_tokens,
        output_tokens: u.completion_tokens,
        total_tokens: u.total_tokens,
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

pub(super) fn chat_response_to_chat_result(
    resp: ChatCompletionResponse,
) -> Result<ChatResult, SdkError> {
    let Some(choice) = resp.choices.first() else {
        return Err(SdkError::api("OpenAI response contained no choices"));
    };

    let mut parts: Vec<MessagePart> = Vec::new();

    if let Some(text) = &choice.message.content {
        if !text.is_empty() {
            parts.push(MessagePart::Text(text.clone()));
        }
    }

    if let Some(tool_calls) = &choice.message.tool_calls {
        for tc in tool_calls {
            parts.push(MessagePart::ToolCall(ToolCall::from_json_input(
                tc.id.clone(),
                tc.function.name.clone(),
                &tc.function.arguments,
            )));
        }
    }

    let has_tool_calls = parts
        .iter()
        .any(|part| matches!(part, MessagePart::ToolCall(_)));
    let provider_finish_reason = choice.finish_reason.as_deref().map(map_finish_reason);
    let finish_reason = finish_reason_with_tool_override(provider_finish_reason, has_tool_calls);

    let usage = resp.usage.map(|u| TokenUsage {
        input_tokens: u.prompt_tokens,
        output_tokens: u.completion_tokens,
        total_tokens: u.total_tokens,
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

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tool::ToolDefinition;
    use serde_json::json;

    #[cfg(feature = "message-stream")]
    #[test]
    fn default_message_stream_options_send_no_temperature_to_gpt5() {
        use crate::runtime::message_stream::{
            MessageStreamOptions, MessageStreamRequest, compose_text_request,
        };

        let ui: MessageStreamRequest = serde_json::from_value(json!({
            "messages": [{ "role": "user", "parts": [{ "type": "text", "text": "Hello" }] }]
        }))
        .unwrap();
        let request = compose_text_request(
            ui,
            "System",
            MessageStreamOptions::default(),
            Vec::<ToolDefinition>::new(),
        )
        .unwrap();

        let body =
            serde_json::to_value(text_request_to_openai("gpt-5.4-nano", &request, true).unwrap())
                .unwrap();

        assert!(body.get("temperature").is_none());
        assert_eq!(body["max_completion_tokens"], 800);
    }

    #[test]
    fn test_map_finish_reason() {
        let cases = [
            ("stop", FinishReason::Stop),
            ("length", FinishReason::Length),
            ("content_filter", FinishReason::ContentFilter),
            ("tool_calls", FinishReason::ToolUse),
        ];

        for (provider_reason, expected) in cases {
            assert_eq!(map_finish_reason(provider_reason), expected);
        }

        let other = map_finish_reason("max_tokens");
        match other {
            FinishReason::Other(s) => assert_eq!(s, "max_tokens"),
            _ => panic!("Expected Other"),
        }
    }

    #[test]
    fn test_chat_response_to_text_result_success() {
        let resp = ChatCompletionResponse {
            id: Some("req_123".to_string()),
            model: Some("gpt-4".to_string()),
            choices: vec![Choice {
                message: AssistantMessage {
                    content: Some("Hello world".to_string()),
                    tool_calls: None,
                },
                finish_reason: Some("stop".to_string()),
            }],
            usage: Some(UsageBody {
                prompt_tokens: Some(10),
                completion_tokens: Some(2),
                total_tokens: Some(12),
            }),
        };

        let res = chat_response_to_text_result(resp).expect("Should succeed");
        assert_eq!(res.text, "Hello world");
        assert!(matches!(res.finish_reason, FinishReason::Stop));
        assert_eq!(res.response.id.as_deref(), Some("req_123"));

        let usg = res.usage.expect("Usage expected");
        assert_eq!(usg.input_tokens, Some(10));
        assert_eq!(usg.output_tokens, Some(2));
        assert_eq!(usg.total_tokens, Some(12));
    }

    #[test]
    fn test_chat_response_to_text_result_missing_finish_reason() {
        let resp = ChatCompletionResponse {
            id: None,
            model: None,
            choices: vec![Choice {
                message: AssistantMessage {
                    content: Some("Hello".to_string()),
                    tool_calls: None,
                },
                finish_reason: None,
            }],
            usage: None,
        };

        let res = chat_response_to_text_result(resp).unwrap();
        match res.finish_reason {
            FinishReason::Other(s) => assert_eq!(s, "unknown"),
            _ => panic!("Expected Other(unknown)"),
        }
    }

    #[test]
    fn test_chat_response_to_text_result_empty_choices() {
        let resp = ChatCompletionResponse {
            id: None,
            model: None,
            choices: vec![],
            usage: None,
        };

        let err = chat_response_to_text_result(resp).unwrap_err();
        match err {
            SdkError::Api { message, .. } => assert!(message.contains("no choices")),
            _ => panic!("Expected API error"),
        }
    }

    #[test]
    fn effort_serializes_as_reasoning_effort() {
        let request = TextRequest::prompt("hello").with_effort(Effort::XHigh);
        let json =
            serde_json::to_value(text_request_to_openai("gpt-5.4", &request, false).unwrap())
                .unwrap();

        assert_eq!(json["reasoning_effort"], "xhigh");
    }

    #[test]
    fn request_without_effort_has_no_reasoning_effort() {
        let request = TextRequest::prompt("hello");
        let json =
            serde_json::to_value(text_request_to_openai("gpt-5.4", &request, false).unwrap())
                .unwrap();

        assert!(json.get("reasoning_effort").is_none());
    }

    #[test]
    fn output_schema_serializes_as_response_format() {
        let schema = json!({"type": "object", "additionalProperties": false});
        let request = TextRequest::prompt("hello").with_output_schema(schema.clone());
        let json =
            serde_json::to_value(text_request_to_openai("gpt-5.4", &request, false).unwrap())
                .unwrap();

        assert_eq!(
            json["response_format"],
            json!({
                "type": "json_schema",
                "json_schema": { "name": "response", "schema": schema, "strict": true }
            })
        );
    }

    #[test]
    fn output_schema_name_is_used_when_set() {
        let request = TextRequest::prompt("hello").with_output_schema(
            crate::core::request::OutputSchema::new(json!({"type": "object"})).with_name("score"),
        );
        let json =
            serde_json::to_value(text_request_to_openai("gpt-5.4", &request, false).unwrap())
                .unwrap();

        assert_eq!(json["response_format"]["json_schema"]["name"], "score");
    }

    #[test]
    fn request_without_output_schema_has_no_response_format() {
        let request = TextRequest::prompt("hello");
        let json =
            serde_json::to_value(text_request_to_openai("gpt-5.4", &request, false).unwrap())
                .unwrap();

        assert!(json.get("response_format").is_none());
    }

    #[test]
    fn max_effort_is_rejected() {
        let request = TextRequest::prompt("hello").with_effort(Effort::Max);
        let error = text_request_to_openai("gpt-5.4", &request, false).unwrap_err();

        assert!(matches!(error, SdkError::Validation(message) if message.contains("Effort::Max")));
    }

    #[test]
    fn test_tool_def_serialization() {
        let req = TextRequest {
            messages: vec![Message::user("hello")],
            max_output_tokens: None,
            temperature: None,
            tools: vec![ToolDefinition::new(
                "get_weather",
                "Get weather for a location",
                json!({ "type": "object", "properties": { "location": { "type": "string" } }, "required": ["location"] }),
            )],
            tool_choice: None,
            ..TextRequest::default()
        };

        let body = text_request_to_openai("gpt-4", &req, false).unwrap();
        assert_eq!(body.tools.len(), 1);
        assert_eq!(body.tools[0].tool_type, "function");
        assert_eq!(body.tools[0].function.name, "get_weather");
        assert_eq!(
            body.tools[0].function.description,
            "Get weather for a location"
        );

        let json = serde_json::to_value(&body.tools[0]).unwrap();
        assert_eq!(json["type"], "function");
        assert_eq!(json["function"]["name"], "get_weather");
    }

    #[test]
    fn test_gpt5_uses_max_completion_tokens() {
        let req = TextRequest {
            messages: vec![Message::user("hello")],
            max_output_tokens: Some(10),
            temperature: None,
            tools: vec![],
            tool_choice: None,
            ..TextRequest::default()
        };

        let body = text_request_to_openai("gpt-5.4-nano", &req, false).unwrap();
        let json = serde_json::to_value(&body).unwrap();

        assert_eq!(json["max_completion_tokens"], 10);
        assert!(json.get("max_tokens").is_none());
    }

    #[test]
    fn test_gpt4_uses_legacy_max_tokens() {
        let req = TextRequest {
            messages: vec![Message::user("hello")],
            max_output_tokens: Some(10),
            temperature: None,
            tools: vec![],
            tool_choice: None,
            ..TextRequest::default()
        };

        let body = text_request_to_openai("gpt-4.1-mini", &req, false).unwrap();
        let json = serde_json::to_value(&body).unwrap();

        assert_eq!(json["max_tokens"], 10);
        assert!(json.get("max_completion_tokens").is_none());
    }

    #[test]
    fn test_tool_choice_auto_serialization() {
        let req = TextRequest {
            messages: vec![Message::user("hi")],
            max_output_tokens: None,
            temperature: None,
            tools: vec![ToolDefinition::new("t", "desc", json!({}))],
            tool_choice: Some(crate::core::tool::ToolChoice::Auto),
            ..TextRequest::default()
        };
        let body = text_request_to_openai("gpt-4", &req, false).unwrap();
        let json = serde_json::to_value(&body).unwrap();
        assert_eq!(json["tool_choice"], "auto");
    }

    #[test]
    fn test_tool_choice_none_serialization() {
        let req = TextRequest {
            messages: vec![Message::user("hi")],
            max_output_tokens: None,
            temperature: None,
            tools: vec![ToolDefinition::new("t", "desc", json!({}))],
            tool_choice: Some(crate::core::tool::ToolChoice::None),
            ..TextRequest::default()
        };
        let body = text_request_to_openai("gpt-4", &req, false).unwrap();
        let json = serde_json::to_value(&body).unwrap();
        assert_eq!(json["tool_choice"], "none");
    }

    #[test]
    fn test_tool_choice_required_serialization() {
        let req = TextRequest {
            messages: vec![Message::user("hi")],
            max_output_tokens: None,
            temperature: None,
            tools: vec![ToolDefinition::new("my_tool", "desc", json!({}))],
            tool_choice: Some(crate::core::tool::ToolChoice::Required {
                name: "my_tool".to_string(),
            }),
            ..TextRequest::default()
        };
        let body = text_request_to_openai("gpt-4", &req, false).unwrap();
        let json = serde_json::to_value(&body).unwrap();
        assert_eq!(json["tool_choice"]["type"], "function");
        assert_eq!(json["tool_choice"]["function"]["name"], "my_tool");
    }

    #[test]
    fn test_message_tool_call_part_to_openai() {
        let msg = Message::assistant_parts(vec![MessagePart::ToolCall(
            crate::core::message::ToolCall::new(
                "call_123",
                "weather",
                json!({"location": "Paris"}),
            ),
        )]);

        let msgs = message_to_chat_messages(&msg);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, "assistant");
        let tool_calls = msgs[0].tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].id, "call_123");
        assert_eq!(tool_calls[0].function.name, "weather");
    }

    #[test]
    fn test_message_tool_result_part_to_openai() {
        let msg = Message::tool_result("call_123", "sunny and warm");

        let msgs = message_to_chat_messages(&msg);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, "tool");
        assert_eq!(msgs[0].content.as_deref(), Some("sunny and warm"));
        assert_eq!(msgs[0].tool_call_id.as_deref(), Some("call_123"));
    }

    #[test]
    fn test_chat_response_to_chat_result_with_tool_calls() {
        let resp = ChatCompletionResponse {
            id: Some("req_1".to_string()),
            model: Some("gpt-4".to_string()),
            choices: vec![Choice {
                message: AssistantMessage {
                    content: None,
                    tool_calls: Some(vec![OaiToolCallIn {
                        id: "call_abc".to_string(),
                        call_type: "function".to_string(),
                        function: OaiFunctionCallIn {
                            name: "get_weather".to_string(),
                            arguments: r#"{"location":"Paris"}"#.to_string(),
                        },
                    }]),
                },
                finish_reason: Some("tool_calls".to_string()),
            }],
            usage: None,
        };

        let result = chat_response_to_chat_result(resp).unwrap();
        assert!(result.has_tool_calls());
        let calls = result.tool_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_abc");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].input["location"], "Paris");
        assert!(matches!(result.finish_reason, FinishReason::ToolUse));
    }

    #[test]
    fn test_chat_response_to_chat_result_preserves_malformed_tool_json() {
        let resp = ChatCompletionResponse {
            id: Some("req_1".to_string()),
            model: Some("gpt-4".to_string()),
            choices: vec![Choice {
                message: AssistantMessage {
                    content: None,
                    tool_calls: Some(vec![OaiToolCallIn {
                        id: "call_bad".to_string(),
                        call_type: "function".to_string(),
                        function: OaiFunctionCallIn {
                            name: "get_weather".to_string(),
                            arguments: r#"{"location":"Paris""#.to_string(),
                        },
                    }]),
                },
                finish_reason: Some("tool_calls".to_string()),
            }],
            usage: None,
        };

        let result = chat_response_to_chat_result(resp).unwrap();
        let calls = result.tool_calls();

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].input, Value::Null);
        assert!(calls[0].has_malformed_input());
        assert_eq!(
            calls[0].malformed_input_raw(),
            Some(r#"{"location":"Paris""#),
        );
    }

    #[test]
    fn test_chat_response_to_chat_result_with_tool_calls_overrides_stop_finish() {
        let resp = ChatCompletionResponse {
            id: Some("req_1".to_string()),
            model: Some("gpt-4".to_string()),
            choices: vec![Choice {
                message: AssistantMessage {
                    content: None,
                    tool_calls: Some(vec![OaiToolCallIn {
                        id: "call_abc".to_string(),
                        call_type: "function".to_string(),
                        function: OaiFunctionCallIn {
                            name: "get_weather".to_string(),
                            arguments: r#"{"location":"Paris"}"#.to_string(),
                        },
                    }]),
                },
                finish_reason: Some("stop".to_string()),
            }],
            usage: None,
        };

        let result = chat_response_to_chat_result(resp).unwrap();

        assert!(result.has_tool_calls());
        assert!(matches!(result.finish_reason, FinishReason::ToolUse));
    }
}
