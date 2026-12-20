//! Amazon Ergo's chat format (its GGUF's `tokenizer.chat_template`): turns `Label<ctrl0>text<ctrl100>` joined by
//! newlines, an assistant turn's reasoning between `<ctrl1>` and `<ctrl2>` (empty when there is none), its tool calls as
//! `<ctrl3>{"name":..,"arguments":..}<ctrl4>`, the tools as a JSON list at the end of the first system turn.

use crate::{Effort, Message};

/// The template's system turn for a conversation without one
const DEFAULT_SYSTEM: &str = "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present yourself as a real human being; act as a helpful assistant.";

fn jstr(s: &str) -> String {
    serde_json::Value::String(s.to_string()).to_string()
}

/// The tools as the template writes them: each `{type, function: {name, description, parameters}}`, the parameters' own
/// keys kept, `type` and `properties` added where the schema has none
fn definitions(tools: &[String]) -> String {
    let defs: Vec<String> = tools.iter().filter_map(|t| serde_json::from_str::<serde_json::Value>(t).ok()).map(|t| {
        let f = t.get("function").cloned().unwrap_or(t);
        let empty = serde_json::Map::new();
        let p = f.get("parameters").and_then(|p| p.as_object()).unwrap_or(&empty);
        let mut parts = Vec::new();
        if !p.contains_key("type") {
            parts.push("\"type\":\"object\"".to_string());
            if !p.contains_key("properties") {
                parts.push("\"properties\":{}".to_string());
            }
        }
        for (k, v) in p {
            parts.push(format!("{}:{v}", jstr(k)));
            if k == "type" && !p.contains_key("properties") {
                parts.push("\"properties\":{}".to_string());
            }
        }
        format!("{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{{{}}}}}}}", jstr(f["name"].as_str().unwrap_or("")),
                jstr(f["description"].as_str().unwrap_or("")), parts.join(","))
    }).collect();
    format!("\nThe tool definition is:\n\n```json\n[{}]\n```", defs.join(","))
}

/// The conversation as Ergo's prompt. Reasoning is on unless the effort is off (the template has no levels)
pub fn ergo_chat(messages: &[Message], effort: Effort, tools: &[String]) -> String {
    let mut s = String::new();
    let mut tools = if tools.is_empty() { None } else { Some(tools) };
    let mut turn = |s: &mut String, label: &str, text: &str| {
        if !s.is_empty() {
            s.push('\n');
        }
        s.push_str(label);
        s.push_str("<ctrl0>");
        s.push_str(text);
        if label == "System" {
            if let Some(t) = tools.take() {
                s.push_str(&definitions(t));
            }
        }
        s.push_str("<ctrl100>");
    };
    if !messages.iter().any(|m| matches!(m.role, "system" | "developer")) {
        turn(&mut s, "System", DEFAULT_SYSTEM);
    }
    for m in messages {
        match m.role {
            "system" | "developer" => turn(&mut s, "System", m.content),
            "user" => turn(&mut s, "User", m.content),
            // (the results come in the order of their calls: a message here has no call id)
            "tool" | "function" => turn(&mut s, "CodeExecutor", m.content),
            "assistant" => {
                let mut t = format!("<ctrl1>{}<ctrl2>{}", m.reasoning.unwrap_or(""), m.content);
                for c in m.calls {
                    let args: Vec<String> = c.args.iter().map(|(k, v)| {
                        // a value as JSON (a string argument as a JSON string)
                        let v = match serde_json::from_str::<serde_json::Value>(v) {
                            Ok(j) if !j.is_string() => j.to_string(),
                            _ => jstr(v),
                        };
                        format!("{}:{v}", jstr(k))
                    }).collect();
                    t += &format!("<ctrl3>{{\"name\":{},\"arguments\":{{{}}}}}<ctrl4>", jstr(&c.name), args.join(","));
                }
                turn(&mut s, "Assistant", &t);
            }
            _ => {}
        }
    }
    s += "\nAssistant<ctrl0><ctrl1>";
    if effort == Effort::Off {
        s += "<ctrl2>";
    }
    s
}

/// Whether a prompt is `ergo_chat`'s: its reply is then read by `ergo_channels`
pub fn is_ergo_prompt(text: &str) -> bool {
    text.ends_with("\nAssistant<ctrl0><ctrl1>") || text.ends_with("\nAssistant<ctrl0><ctrl1><ctrl2>")
}

/// Ergo's reply as it streams (`thinking`: the prompt left its reasoning open): the reasoning up to `<ctrl2>`, the answer,
/// each complete tool call written into it as `<tool_call>{"name": .., "arguments": {..}}</tool_call>`; and whether the
/// answer has begun. A tail that could begin a marker, and a call not closed yet, are held back.
pub fn ergo_channels(raw: &str, thinking: bool) -> (String, String, bool) {
    let hold = |t: &str| {
        let cut = t.rfind('<').filter(|i| "<ctrl100>".starts_with(&t[*i..]) || ["<ctrl2>", "<ctrl3>", "<ctrl4>"].iter().any(|m| m.starts_with(&t[*i..])));
        t[..cut.unwrap_or(t.len())].to_string()
    };
    let (reasoning, mut rest) = match raw.split_once("<ctrl2>") {
        _ if !thinking => (String::new(), raw),
        Some((r, a)) => (r.to_string(), a),
        // (a call made straight from the reasoning)
        None => match raw.find("<ctrl3>") {
            Some(i) => (raw[..i].to_string(), &raw[i..]),
            None => return (hold(raw), String::new(), false),
        },
    };
    rest = rest.split("<ctrl100>").next().unwrap_or(rest);
    let mut content = String::new();
    while let Some(i) = rest.find("<ctrl3>") {
        content += &rest[..i];
        let body = &rest[i + "<ctrl3>".len()..];
        let Some(e) = body.find("<ctrl4>") else { return (reasoning, content, true) };
        content += &format!("<tool_call>{}</tool_call>", body[..e].trim());
        rest = &body[e + "<ctrl4>".len()..];
    }
    content += &hold(rest);
    (reasoning, content, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{qwen_tool_calls, ToolCall};

    #[test]
    fn the_template() {
        let m = [Message { role: "system", content: "S", ..Default::default() }, Message { role: "user", content: "Hi", ..Default::default() }];
        assert_eq!(ergo_chat(&m, Effort::Off, &[]), "System<ctrl0>S<ctrl100>\nUser<ctrl0>Hi<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>");
        let calls = [ToolCall { name: "f".into(), args: vec![("a".into(), "x".into()), ("n".into(), "3".into())], ..Default::default() }];
        let m = [Message { role: "user", content: "Hi", ..Default::default() }, Message { role: "assistant", calls: &calls, ..Default::default() },
                 Message { role: "tool", content: "ok", ..Default::default() }];
        let s = ergo_chat(&m, Effort::High, &["{\"type\":\"function\",\"function\":{\"name\":\"f\"}}".into()]);
        assert!(s.starts_with("System<ctrl0>You are Ergo"));
        assert!(s.contains("assistant.\nThe tool definition is:\n\n```json\n[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"description\":\"\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]\n```<ctrl100>\nUser"), "{s}");
        assert!(s.ends_with("\nAssistant<ctrl0><ctrl1><ctrl2><ctrl3>{\"name\":\"f\",\"arguments\":{\"a\":\"x\",\"n\":3}}<ctrl4><ctrl100>\nCodeExecutor<ctrl0>ok<ctrl100>\nAssistant<ctrl0><ctrl1>"), "{s}");
    }

    /// The prompts llama.cpp renders from the GGUF's own template (its server's /apply-template), thinking on and off
    #[test]
    fn llama_cpp_renders_the_same() {
        let user = |t| Message { role: "user", content: t, ..Default::default() };
        let rome = "Write a detailed history of the Roman Empire from Augustus to the fall of the West: emperors, wars, economy, religion, daily life. Be thorough.\n";
        assert_eq!(ergo_chat(&[user(rome)], Effort::Off, &[]), "System<ctrl0>You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present yourself as a real human being; act as a helpful assistant.<ctrl100>\nUser<ctrl0>Write a detailed history of the Roman Empire from Augustus to the fall of the West: emperors, wars, economy, religion, daily life. Be thorough.\n<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>");
        assert_eq!(ergo_chat(&[user(rome)], Effort::Default, &[]), "System<ctrl0>You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present yourself as a real human being; act as a helpful assistant.<ctrl100>\nUser<ctrl0>Write a detailed history of the Roman Empire from Augustus to the fall of the West: emperors, wars, economy, religion, daily life. Be thorough.\n<ctrl100>\nAssistant<ctrl0><ctrl1>");
        let turns = [Message { role: "system", content: "Be brief.", ..Default::default() }, user("Hi"),
                     Message { role: "assistant", content: "Hello.", reasoning: Some("greet"), ..Default::default() }, user("Bye")];
        assert_eq!(ergo_chat(&turns, Effort::High, &[]), "System<ctrl0>Be brief.<ctrl100>\nUser<ctrl0>Hi<ctrl100>\nAssistant<ctrl0><ctrl1>greet<ctrl2>Hello.<ctrl100>\nUser<ctrl0>Bye<ctrl100>\nAssistant<ctrl0><ctrl1>");
        let tool = r#"{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{"a":{"type":"string"}}}}}"#;
        assert_eq!(ergo_chat(&[user("Hi")], Effort::Low, &[tool.into()]), "System<ctrl0>You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present yourself as a real human being; act as a helpful assistant.\nThe tool definition is:\n\n```json\n[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"description\":\"d\",\"parameters\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}}}}}]\n```<ctrl100>\nUser<ctrl0>Hi<ctrl100>\nAssistant<ctrl0><ctrl1>");
    }

    #[test]
    fn the_reply() {
        assert_eq!(ergo_channels("think<ct", true), ("think".into(), String::new(), false));
        assert_eq!(ergo_channels("think<ctrl2>a < b", true), ("think".into(), "a < b".into(), true));
        assert_eq!(ergo_channels("plain<ctrl100>", false), (String::new(), "plain".into(), true));
        let (_, c, _) = ergo_channels("t<ctrl2>Ok.<ctrl3>{\"name\":\"f\",\"arguments\":{\"a\":1}}<ctrl4>", true);
        assert_eq!(qwen_tool_calls(&c).1, vec![ToolCall { name: "f".into(), args: vec![("a".into(), "1".into())], ..Default::default() }]);
    }
}
