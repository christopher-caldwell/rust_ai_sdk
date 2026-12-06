use std::collections::HashSet;

use serde_json::Value;

use super::tool::{ToolChoice, ToolDefinition};
use super::{
    error::SdkError,
    message::{Message, MessagePart, Role, ToolResult},
};

/// Provider-neutral request for text, chat, streaming, and tool-calling APIs.
///
/// Prefer [`TextRequest::builder`] for examples and public application code. The
/// fields remain public so advanced callers can inspect or adapt requests at API
/// boundaries.
#[derive(Debug, Clone, Default)]
pub struct TextRequest {
    /// Ordered system, user, assistant, and tool-result messages.
    pub messages: Vec<Message>,
    /// Maximum output tokens requested from the provider.
    pub max_output_tokens: Option<u32>,
    /// Sampling temperature in the provider-neutral range `0.0..=2.0`.
    pub temperature: Option<f32>,
    /// Tools advertised to the model.
    pub tools: Vec<ToolDefinition>,
    /// Tool-selection policy.
    pub tool_choice: Option<ToolChoice>,
    /// How much effort (thinking, output length) the model should spend.
    ///
    /// `None` (the default) leaves the setting out, so the model uses its own
    /// default. Providers return [`SdkError::Validation`] for a level they have
    /// no equivalent for; a level the provider has but the chosen model does
    /// not support is reported by the provider API as a normal error.
    pub effort: Option<Effort>,
    /// JSON Schema the reply must conform to.
    ///
    /// When set, the reply text in [`TextResult::text`](crate::core::result::TextResult::text)
    /// is a JSON document matching the schema. The schema is passed to the
    /// provider unchanged, so provider-specific schema limits are reported as
    /// provider errors.
    pub output_schema: Option<OutputSchema>,
}

/// JSON Schema that constrains the model's reply.
///
/// Sent as Anthropic `output_config.format`, OpenAI
/// `response_format.json_schema` (with `strict: true`), and Gemini
/// `responseJsonSchema`.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputSchema {
    /// Optional schema name. Only OpenAI uses it; it defaults to `"response"`
    /// there and is ignored by the other providers.
    pub name: Option<String>,
    /// The JSON Schema object.
    pub schema: Value,
}

impl OutputSchema {
    /// Create an output schema without a name.
    pub fn new(schema: Value) -> Self {
        Self { name: None, schema }
    }

    #[must_use]
    /// Set the schema name (used by OpenAI only).
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }
}

impl From<Value> for OutputSchema {
    fn from(schema: Value) -> Self {
        Self::new(schema)
    }
}

/// Provider-neutral effort level.
///
/// Maps to Anthropic `output_config.effort`, OpenAI `reasoning_effort`, and
/// Gemini `thinkingConfig.thinkingLevel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Effort {
    /// Lowest effort: fastest, fewest output tokens.
    Low,
    /// Medium effort.
    Medium,
    /// High effort.
    High,
    /// Extra-high effort.
    XHigh,
    /// Maximum effort.
    Max,
}

impl Effort {
    /// Lowercase wire name shared by most providers (`"low"`, `"xhigh"`, ...).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }
}

impl TextRequest {
    /// Build a request from an existing message list.
    pub fn new(messages: impl Into<Vec<Message>>) -> Self {
        Self {
            messages: messages.into(),
            ..Self::default()
        }
    }

    /// Start a fluent request builder.
    pub fn builder() -> TextRequestBuilder {
        TextRequestBuilder::default()
    }

    /// Build a request containing one user message.
    pub fn prompt(prompt: impl Into<String>) -> Self {
        Self {
            messages: vec![Message::user(prompt)],
            ..Self::default()
        }
    }

    #[must_use]
    /// Append a message without validating the complete request yet.
    pub fn with_message(mut self, message: Message) -> Self {
        self.messages.push(message);
        self
    }

    #[must_use]
    /// Set the maximum number of generated tokens.
    pub fn with_max_output_tokens(mut self, tokens: u32) -> Self {
        self.max_output_tokens = Some(tokens);
        self
    }

    #[must_use]
    /// Set the provider-neutral sampling temperature.
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    #[must_use]
    /// Replace the advertised tool definitions.
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    #[must_use]
    /// Set the tool-selection policy.
    pub fn with_tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = Some(choice);
        self
    }

    #[must_use]
    /// Set the effort level.
    pub fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = Some(effort);
        self
    }

    #[must_use]
    /// Constrain the reply to a JSON Schema.
    pub fn with_output_schema(mut self, schema: impl Into<OutputSchema>) -> Self {
        self.output_schema = Some(schema.into());
        self
    }

    /// Validate request shape before sending it to a provider.
    pub fn validate(&self) -> Result<(), SdkError> {
        validate_request_has_messages(self)?;
        validate_generation_options(self)?;
        validate_output_schema(self)?;
        validate_tool_definitions(self)?;
        validate_tool_choice(self)?;
        validate_message_sequence(self)?;

        Ok(())
    }
}

/// Fluent builder for [`TextRequest`].
#[derive(Debug, Default)]
pub struct TextRequestBuilder {
    request: TextRequest,
}

impl TextRequestBuilder {
    #[must_use]
    /// Append one message.
    pub fn message(mut self, message: Message) -> Self {
        self.request.messages.push(message);
        self
    }

    #[must_use]
    /// Replace the complete message history.
    pub fn messages(mut self, messages: impl Into<Vec<Message>>) -> Self {
        self.request.messages = messages.into();
        self
    }

    #[must_use]
    /// Append a user prompt.
    pub fn prompt(mut self, prompt: impl Into<String>) -> Self {
        self.request.messages.push(Message::user(prompt));
        self
    }

    #[must_use]
    /// Append a trusted system instruction.
    pub fn system(mut self, text: impl Into<String>) -> Self {
        self.request.messages.push(Message::system(text));
        self
    }

    #[must_use]
    /// Set the maximum number of generated tokens.
    pub fn max_output_tokens(mut self, tokens: u32) -> Self {
        self.request.max_output_tokens = Some(tokens);
        self
    }

    #[must_use]
    /// Set the provider-neutral sampling temperature.
    pub fn temperature(mut self, temperature: f32) -> Self {
        self.request.temperature = Some(temperature);
        self
    }

    #[must_use]
    /// Replace the advertised tool definitions.
    pub fn tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.request.tools = tools;
        self
    }

    #[must_use]
    /// Set the tool-selection policy.
    pub fn tool_choice(mut self, choice: ToolChoice) -> Self {
        self.request.tool_choice = Some(choice);
        self
    }

    #[must_use]
    /// Set the effort level.
    pub fn effort(mut self, effort: Effort) -> Self {
        self.request.effort = Some(effort);
        self
    }

    #[must_use]
    /// Constrain the reply to a JSON Schema.
    pub fn output_schema(mut self, schema: impl Into<OutputSchema>) -> Self {
        self.request.output_schema = Some(schema.into());
        self
    }

    /// Validate and build the request.
    pub fn build(self) -> Result<TextRequest, SdkError> {
        self.request.validate()?;
        Ok(self.request)
    }

    /// Validate and build the request.
    ///
    /// This compatibility alias is equivalent to [`Self::build`].
    pub fn try_build(self) -> Result<TextRequest, SdkError> {
        self.build()
    }

    /// Build without validation.
    ///
    /// This is intended for adapters that deliberately validate at a later
    /// boundary. Most application code should use [`Self::build`].
    #[must_use]
    pub fn build_unchecked(self) -> TextRequest {
        self.request
    }
}

fn validate_request_has_messages(request: &TextRequest) -> Result<(), SdkError> {
    if request.messages.is_empty() {
        return Err(SdkError::Validation(
            "TextRequest must contain at least one message".to_string(),
        ));
    }

    Ok(())
}

fn validate_generation_options(request: &TextRequest) -> Result<(), SdkError> {
    if matches!(request.max_output_tokens, Some(0)) {
        return Err(SdkError::Validation(
            "max_output_tokens must be greater than zero".to_string(),
        ));
    }

    if let Some(temperature) = request.temperature {
        let is_finite = temperature.is_finite();
        let is_in_range = (0.0..=2.0).contains(&temperature);

        if !is_finite || !is_in_range {
            return Err(SdkError::Validation(
                "temperature must be a finite value between 0.0 and 2.0".to_string(),
            ));
        }
    }

    Ok(())
}

fn validate_output_schema(request: &TextRequest) -> Result<(), SdkError> {
    let Some(output_schema) = &request.output_schema else {
        return Ok(());
    };

    if !output_schema.schema.is_object() {
        return Err(SdkError::Validation(
            "output_schema must be a JSON object".to_string(),
        ));
    }

    if matches!(&output_schema.name, Some(name) if name.trim().is_empty()) {
        return Err(SdkError::Validation(
            "output_schema name must not be empty when set".to_string(),
        ));
    }

    Ok(())
}

fn validate_tool_definitions(request: &TextRequest) -> Result<(), SdkError> {
    let mut names = HashSet::new();

    for (tool_index, tool) in request.tools.iter().enumerate() {
        tool.validate().map_err(|error| {
            SdkError::Validation(format!("tool definition {tool_index}: {}", error.message()))
        })?;
        if !names.insert(tool.name.as_str()) {
            return Err(SdkError::Validation(format!(
                "duplicate tool definition name: {}",
                tool.name,
            )));
        }
    }

    Ok(())
}

fn validate_tool_choice(request: &TextRequest) -> Result<(), SdkError> {
    let Some(tool_choice) = &request.tool_choice else {
        return Ok(());
    };

    match tool_choice {
        ToolChoice::Auto => validate_auto_tool_choice(request),
        ToolChoice::None => Ok(()),
        ToolChoice::Required { name } => validate_required_tool_choice(request, name),
    }
}

fn validate_auto_tool_choice(request: &TextRequest) -> Result<(), SdkError> {
    if request.tools.is_empty() {
        return Err(SdkError::Validation(
            "tool_choice Auto requires at least one tool definition".to_string(),
        ));
    }

    Ok(())
}

fn validate_required_tool_choice(request: &TextRequest, name: &str) -> Result<(), SdkError> {
    if name.trim().is_empty() {
        return Err(SdkError::Validation(
            "tool_choice Required must name a tool".to_string(),
        ));
    }

    let required_tool_exists = request.tools.iter().any(|tool| tool.name == name);
    if !required_tool_exists {
        return Err(SdkError::Validation(format!(
            "tool_choice Required references unknown tool: {name}",
        )));
    }

    Ok(())
}

fn validate_message_sequence(request: &TextRequest) -> Result<(), SdkError> {
    let mut pending_tool_calls = HashSet::new();
    let mut seen_tool_calls = HashSet::new();
    let mut seen_conversation_message = false;

    for (message_index, message) in request.messages.iter().enumerate() {
        if matches!(message.role, Role::System) {
            if seen_conversation_message {
                return Err(SdkError::Validation(format!(
                    "message {message_index} has role System after the conversation started",
                )));
            }
        } else {
            seen_conversation_message = true;
        }

        if !pending_tool_calls.is_empty() && !matches!(message.role, Role::Tool) {
            return Err(SdkError::Validation(format!(
                "message {message_index} must resolve pending tool calls before another conversational message",
            )));
        }

        validate_message_content_storage(message_index, message)?;
        validate_message_shape(message_index, message)?;
        validate_tool_results(message_index, message, &mut pending_tool_calls)?;
        collect_assistant_tool_calls(
            message_index,
            message,
            &mut pending_tool_calls,
            &mut seen_tool_calls,
        )?;
    }

    if !pending_tool_calls.is_empty() {
        let mut ids = pending_tool_calls.into_iter().collect::<Vec<_>>();
        ids.sort();
        return Err(SdkError::Validation(format!(
            "request ends with unresolved tool calls: {}",
            ids.join(", "),
        )));
    }

    Ok(())
}

fn validate_message_content_storage(
    message_index: usize,
    message: &Message,
) -> Result<(), SdkError> {
    if message.parts().is_empty() {
        return Err(SdkError::Validation(format!(
            "message {message_index} is empty",
        )));
    }

    Ok(())
}

fn validate_message_shape(message_index: usize, message: &Message) -> Result<(), SdkError> {
    match message.role {
        Role::System => validate_system_message(message_index, message),
        Role::User => validate_user_message(message_index, message),
        Role::Assistant => validate_assistant_message(message_index, message),
        Role::Tool => validate_tool_message(message_index, message),
    }
}

fn validate_system_message(message_index: usize, message: &Message) -> Result<(), SdkError> {
    for part in message.effective_parts() {
        if !matches!(part, MessagePart::Text(_)) {
            return Err(SdkError::Validation(format!(
                "message {message_index} has role System but contains non-text parts",
            )));
        }
    }

    Ok(())
}

fn validate_user_message(message_index: usize, message: &Message) -> Result<(), SdkError> {
    for part in message.effective_parts() {
        if !matches!(part, MessagePart::Text(_)) {
            return Err(SdkError::Validation(format!(
                "message {message_index} has role User but contains non-text parts",
            )));
        }
    }

    Ok(())
}

fn validate_assistant_message(message_index: usize, message: &Message) -> Result<(), SdkError> {
    for part in message.effective_parts() {
        if matches!(part, MessagePart::ToolResult(_)) {
            return Err(SdkError::Validation(format!(
                "message {message_index} has role Assistant but contains a tool result",
            )));
        }
    }

    Ok(())
}

fn validate_tool_message(message_index: usize, message: &Message) -> Result<(), SdkError> {
    if message.parts().is_empty() {
        return Err(SdkError::Validation(format!(
            "message {message_index} has role Tool but no tool result parts",
        )));
    }

    for part in message.parts() {
        if !matches!(part, MessagePart::ToolResult(_)) {
            return Err(SdkError::Validation(format!(
                "message {message_index} has role Tool but contains non-tool-result parts",
            )));
        }
    }

    Ok(())
}

fn validate_tool_results(
    message_index: usize,
    message: &Message,
    pending_tool_calls: &mut HashSet<String>,
) -> Result<(), SdkError> {
    for part in message.parts() {
        let MessagePart::ToolResult(result) = part else {
            continue;
        };

        validate_tool_result_id(message_index, result)?;

        let has_prior_tool_call = pending_tool_calls.remove(&result.tool_call_id);
        if !has_prior_tool_call {
            return Err(SdkError::Validation(format!(
                "message {message_index} references unknown or already-used tool call id: {}",
                result.tool_call_id,
            )));
        }
    }

    Ok(())
}

fn validate_tool_result_id(message_index: usize, result: &ToolResult) -> Result<(), SdkError> {
    if result.tool_call_id.trim().is_empty() {
        return Err(SdkError::Validation(format!(
            "message {message_index} contains a tool result without a tool_call_id",
        )));
    }

    Ok(())
}

fn collect_assistant_tool_calls(
    message_index: usize,
    message: &Message,
    pending_tool_calls: &mut HashSet<String>,
    seen_tool_calls: &mut HashSet<String>,
) -> Result<(), SdkError> {
    for part in message.parts() {
        let MessagePart::ToolCall(call) = part else {
            continue;
        };

        if call.id.trim().is_empty() {
            return Err(SdkError::Validation(format!(
                "message {message_index} contains a tool call without an id",
            )));
        }

        if call.name.trim().is_empty() {
            return Err(SdkError::Validation(format!(
                "message {message_index} contains a tool call without a name",
            )));
        }

        if !seen_tool_calls.insert(call.id.clone()) {
            return Err(SdkError::Validation(format!(
                "message {message_index} reuses tool call id: {}",
                call.id,
            )));
        }
        pending_tool_calls.insert(call.id.clone());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn builder_sets_messages_and_options() {
        let request = TextRequest::builder()
            .system("be concise")
            .prompt("hello")
            .max_output_tokens(128)
            .temperature(0.2)
            .tools(vec![ToolDefinition::new(
                "lookup",
                "Look something up",
                json!({"type": "object"}),
            )])
            .tool_choice(ToolChoice::Auto)
            .effort(Effort::Low)
            .build()
            .unwrap();

        assert_eq!(request.messages.len(), 2);
        assert_eq!(request.max_output_tokens, Some(128));
        assert_eq!(request.temperature, Some(0.2));
        assert_eq!(request.tools.len(), 1);
        assert!(matches!(request.tool_choice, Some(ToolChoice::Auto)));
        assert_eq!(request.effort, Some(Effort::Low));
    }

    #[test]
    fn builder_sets_output_schema() {
        let request = TextRequest::builder()
            .prompt("score this")
            .output_schema(OutputSchema::new(json!({"type": "object"})).with_name("score"))
            .build()
            .unwrap();

        let schema = request.output_schema.unwrap();
        assert_eq!(schema.name.as_deref(), Some("score"));
        assert_eq!(schema.schema, json!({"type": "object"}));
    }

    #[test]
    fn validation_rejects_non_object_output_schema() {
        let request = TextRequest::prompt("hello").with_output_schema(json!("not a schema"));

        let error = request.validate().unwrap_err();

        assert!(matches!(
            error,
            SdkError::Validation(message) if message.contains("output_schema")
        ));
    }

    #[test]
    fn validation_rejects_empty_output_schema_name() {
        let request = TextRequest::prompt("hello")
            .with_output_schema(OutputSchema::new(json!({"type": "object"})).with_name(" "));

        assert!(request.validate().is_err());
    }

    #[test]
    fn validation_rejects_empty_requests() {
        let error = TextRequest::default().validate().unwrap_err();

        assert!(matches!(
            error,
            SdkError::Validation(message) if message.contains("at least one message")
        ));
    }

    #[test]
    fn validation_rejects_empty_messages() {
        let request = TextRequest::new(vec![Message::from_parts(Role::User, vec![])]);

        let error = request.validate().unwrap_err();

        assert!(matches!(
            error,
            SdkError::Validation(message) if message.contains("is empty")
        ));
    }

    #[test]
    fn validation_rejects_tool_result_on_user_role() {
        let request = TextRequest::new(vec![Message::from_parts(
            Role::User,
            vec![MessagePart::ToolResult(ToolResult::new(
                "call_1",
                json!({"ok": true}),
            ))],
        )]);

        let error = request.validate().unwrap_err();

        assert!(matches!(
            error,
            SdkError::Validation(message) if message.contains("role User")
        ));
    }

    #[test]
    fn validation_accepts_structured_tool_result_continuation() {
        let request = TextRequest::new(vec![
            Message::user("weather"),
            Message::assistant_parts(vec![MessagePart::ToolCall(
                crate::core::message::ToolCall::new(
                    "call_1",
                    "get_weather",
                    json!({"location": "Paris"}),
                ),
            )]),
            Message::tool_result("call_1", json!({"forecast": "cloudy"})),
        ]);

        request.validate().unwrap();
    }

    #[test]
    fn validation_rejects_tool_result_without_prior_tool_call() {
        let request = TextRequest::new(vec![Message::tool_result(
            "call_1",
            json!({"forecast": "cloudy"}),
        )]);

        let error = request.validate().unwrap_err();

        assert!(matches!(
            error,
            SdkError::Validation(message) if message.contains("unknown or already-used")
        ));
    }

    #[test]
    fn validation_rejects_required_tool_choice_for_unknown_tool() {
        let request = TextRequest::prompt("hello").with_tool_choice(ToolChoice::required("lookup"));

        let error = request.validate().unwrap_err();

        assert!(matches!(
            error,
            SdkError::Validation(message) if message.contains("unknown tool")
        ));
    }

    #[test]
    fn validation_rejects_unresolved_tool_calls() {
        let request = TextRequest::new(vec![
            Message::user("weather"),
            Message::assistant_parts(vec![MessagePart::ToolCall(
                crate::core::message::ToolCall::new("call_1", "weather", json!({})),
            )]),
        ]);

        let error = request.validate().unwrap_err();

        assert!(matches!(
            error,
            SdkError::Validation(message) if message.contains("unresolved tool calls")
        ));
    }

    #[test]
    fn validation_rejects_conversation_before_tool_results() {
        let request = TextRequest::new(vec![
            Message::user("weather"),
            Message::assistant_parts(vec![MessagePart::ToolCall(
                crate::core::message::ToolCall::new("call_1", "weather", json!({})),
            )]),
            Message::user("never mind"),
            Message::tool_result("call_1", json!({"ok": true})),
        ]);

        let error = request.validate().unwrap_err();

        assert!(matches!(
            error,
            SdkError::Validation(message) if message.contains("must resolve pending tool calls")
        ));
    }

    #[test]
    fn validation_rejects_system_messages_after_conversation_start() {
        let request = TextRequest::new(vec![Message::user("hello"), Message::system("override")]);

        let error = request.validate().unwrap_err();

        assert!(matches!(
            error,
            SdkError::Validation(message) if message.contains("after the conversation started")
        ));
    }

    #[test]
    fn validation_rejects_invalid_tool_definitions() {
        let request = TextRequest::prompt("hello").with_tools(vec![ToolDefinition::new(
            "lookup",
            "",
            json!("not a schema object"),
        )]);

        let error = request.validate().unwrap_err();

        assert!(matches!(
            error,
            SdkError::Validation(message) if message.contains("non-empty description")
        ));
    }

    #[test]
    fn validation_rejects_duplicate_tool_names() {
        let request = TextRequest::prompt("hello").with_tools(vec![
            ToolDefinition::new("lookup", "First", json!({"type": "object"})),
            ToolDefinition::new("lookup", "Second", json!({"type": "object"})),
        ]);

        let error = request.validate().unwrap_err();

        assert!(matches!(
            error,
            SdkError::Validation(message) if message.contains("duplicate tool definition")
        ));
    }
}
