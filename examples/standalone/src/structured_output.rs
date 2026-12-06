// Effort + JSON output against every provider whose API key is set.
//
// Keys: ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY (any subset).
// Models: ANTHROPIC_MODEL, OPENAI_MODEL, GEMINI_MODEL override the defaults.

use another_ai_sdk::{
    core::{
        model::LanguageModel,
        request::{Effort, OutputSchema, TextRequest},
    },
    providers::{anthropic::AnthropicChatModel, gemini::GeminiChatModel, openai::OpenAiChatModel},
    runtime::generate::generate_text,
};
use serde_json::{Value, json};

const PROMPT: &str = "Rate how likely this message is spam, from 0 (not spam) to 10 \
    (certainly spam): \"CONGRATULATIONS! You won a free cruise. Click here to claim.\"";

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut ran = 0;
    let mut failed = 0;

    if let Ok(key) = std::env::var("ANTHROPIC_API_KEY") {
        let id = model_id("ANTHROPIC_MODEL", "claude-haiku-5-5");
        let model = AnthropicChatModel::new(key, id.clone())?;
        failed += run("anthropic", &id, &model, Effort::Low).await;
        ran += 1;
    }

    if let Ok(key) = std::env::var("OPENAI_API_KEY") {
        let id = model_id("OPENAI_MODEL", "gpt-5.4-mini");
        let model = OpenAiChatModel::new(key, id.clone())?;
        failed += run("openai", &id, &model, Effort::Low).await;
        ran += 1;
    }

    if let Ok(key) = std::env::var("GEMINI_API_KEY") {
        let id = model_id("GEMINI_MODEL", "gemini-3-flash-preview");
        let model = GeminiChatModel::new(key, id.clone())?;
        failed += run("gemini", &id, &model, Effort::Low).await;
        ran += 1;
    }

    if ran == 0 {
        return Err("set at least one of ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY".into());
    }
    if failed > 0 {
        return Err(format!("{failed} check(s) failed").into());
    }
    println!("\nall checks passed");
    Ok(())
}

fn model_id(var: &str, default: &str) -> String {
    std::env::var(var).unwrap_or_else(|_| default.to_string())
}

fn score_schema() -> Value {
    json!({
        "type": "object",
        "properties": { "score": { "type": "integer" } },
        "required": ["score"],
        "additionalProperties": false
    })
}

/// Runs effort-only, schema-only, and effort+schema requests. Returns the
/// number of failed checks.
async fn run(provider: &str, id: &str, model: &impl LanguageModel, effort: Effort) -> u32 {
    println!("\n== {provider} ({id})");
    let mut failed = 0;

    let effort_only = TextRequest::builder()
        .prompt("Reply with one word: hello")
        .max_output_tokens(2048)
        .effort(effort)
        .build_unchecked();
    match generate_text(model, effort_only).await {
        Ok(result) => println!("  effort only     ok: {:?}", result.text.trim()),
        Err(error) => {
            failed += 1;
            println!("  effort only     FAILED: {error}");
        }
    }

    for (label, with_effort) in [("schema only", false), ("effort + schema", true)] {
        let mut builder = TextRequest::builder()
            .prompt(PROMPT)
            .max_output_tokens(2048)
            .output_schema(OutputSchema::new(score_schema()).with_name("spam_score"));
        if with_effort {
            builder = builder.effort(effort);
        }

        match generate_text(model, builder.build_unchecked()).await {
            Ok(result) => match serde_json::from_str::<Value>(&result.text) {
                Ok(value) if value["score"].is_i64() => println!(
                    "  {label:<15} ok: {value} (finish: {:?})",
                    result.finish_reason
                ),
                _ => {
                    failed += 1;
                    println!(
                        "  {label:<15} FAILED: reply is not {{\"score\": int}}: {:?}",
                        result.text
                    );
                }
            },
            Err(error) => {
                failed += 1;
                println!("  {label:<15} FAILED: {error}");
            }
        }
    }

    failed
}
