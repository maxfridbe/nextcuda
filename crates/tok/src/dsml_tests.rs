//! (From nextsycl's crates/tok/src/dsml_tests.rs, 1776320c: the tests that need no protected-marker tokenizer.)
//! The DSML encoder against DeepSeek's own test cases (crates/tok/testdata/deepseek-dsml, MIT: its LICENSE), the reply
//! parser, the protected control markers and the chat functions.

use crate::dsml::*;
use crate::{Effort, Message, ToolCall};

const V41: [(&str, &str); 5] = [
    (include_str!("../testdata/deepseek-dsml/v41/test_input_1.json"), include_str!("../testdata/deepseek-dsml/v41/test_output_1.txt")),
    (include_str!("../testdata/deepseek-dsml/v41/test_input_2.json"), include_str!("../testdata/deepseek-dsml/v41/test_output_2.txt")),
    (include_str!("../testdata/deepseek-dsml/v41/test_input_3.json"), include_str!("../testdata/deepseek-dsml/v41/test_output_3.txt")),
    (include_str!("../testdata/deepseek-dsml/v41/test_input_4.json"), include_str!("../testdata/deepseek-dsml/v41/test_output_4.txt")),
    (include_str!("../testdata/deepseek-dsml/v41/test_input_5.json"), include_str!("../testdata/deepseek-dsml/v41/test_output_5.txt")),
];
/// The reference's `load_cases` + `encode_case` for one input file
pub(crate) fn run_case(input: &str, v41: bool, protect: bool, default_thinking: bool) -> String {
    let j = parse_json(input).expect("the case is JSON");
    let (msgs, tools, mode, effort) = match &j {
        J::Obj(_) => (j.get("messages"), j.get("tools"), j.get("thinking_mode"), j.get("reasoning_effort")),
        _ => (Some(&j), None, None, None),
    };
    let J::Arr(list) = msgs.expect("messages") else { panic!("messages") };
    let mut messages: Vec<RMsg> = list.iter().map(|m| RMsg::from_json(m, v41).expect("a message")).collect();
    if let Some(J::Arr(t)) = tools {
        messages[0].tools = t.clone();
    }
    let thinking = match mode.and_then(J::as_str) {
        Some(m) => m == "thinking",
        None => default_thinking,
    };
    let effort_prompt = if v41 { effort_text(effort_budget(effort.unwrap_or(&J::Null)).expect("an effort")) } else { String::new() };
    encode(Vec::new(), messages, &Opts { v41, protect, thinking, drop_thinking: true, bos: true, effort_prompt }).expect("encodes")
}

#[test]
fn v41_1214_encodes_deepseeks_five_cases_byte_for_byte() {
    for (i, (input, want)) in V41.iter().enumerate() {
        assert_eq!(run_case(input, true, true, false), *want, "case {}", i + 1);
    }
}

#[test]
fn json_keeps_key_order_and_writes_as_python() {
    let j = parse_json(r#"{"b": 1, "a": [1.50, 2e3, -0.0, "xé\n\"", null, true], "c": {"z": 1, "y": 2}}"#).unwrap();
    assert_eq!(dump_json(&j), r#"{"b": 1, "a": [1.5, 2000.0, -0.0, "xé\n\"", null, true], "c": {"z": 1, "y": 2}}"#);
    assert_eq!(dump_json(&parse_json("1e-7").unwrap()), "1e-07");
    assert_eq!(ordered_args(r#"{"z": "s", "a": 5, "m": {"q": 1, "b": 2}}"#).unwrap(),
               vec![("z".to_string(), "s".to_string()), ("a".into(), "5".into()), ("m".into(), r#"{"q": 1, "b": 2}"#.into())]);
    assert_eq!(ordered_tools(br#"{"model": "m", "tools": [{"type": "function", "function": {"name": "f", "description": "d"}}]}"#).unwrap(),
               vec![r#"{"type": "function", "function": {"name": "f", "description": "d"}}"#.to_string()]);
    assert!(parse_json("{").is_none() && parse_json("[1,]").is_none() && parse_json("1 2").is_none());
}

#[test]
fn numeric_effort_mid_conversation_system_and_tool_namespaces() {
    let m = |j: &str| RMsg::from_json(&parse_json(j).unwrap(), true).unwrap();
    let msgs = vec![m(r#"{"role": "system", "content": "sys"}"#), m(r#"{"role": "user", "content": "q1"}"#),
                    m(r#"{"role": "assistant", "content": "a1", "reasoning_content": "r1"}"#), m(r#"{"role": "system", "content": "mid sys"}"#)];
    let p = encode(Vec::new(), msgs, &Opts { v41: true, protect: true, thinking: true, drop_thinking: true, bos: true, effort_prompt: effort_text(88) }).unwrap();
    assert_eq!(p, format!("<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}><\u{ff5c}System\u{ff5c}>{}sys<\u{ff5c}User\u{ff5c}>q1<\u{ff5c}Assistant\u{ff5c}></think>a1<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}><\u{ff5c}System\u{ff5c}>mid sys<\u{ff5c}Assistant\u{ff5c}><think>", effort_text(88)));
    assert_eq!(effort_budget(&J::Str("low".into())), Ok(50));
    assert!(effort_budget(&J::Num("0".into())).is_err() && effort_budget(&J::Num("101".into())).is_err() && effort_budget(&J::Str("x".into())).is_err());
    // a namespaced tool: its qualified name, the namespace's description joined to its own
    let tools = parse_json(r#"[{"type": "function", "namespace": {"name": "ns", "description": "NS"}, "function": {"name": "f", "description": "own"}}]"#).unwrap();
    let J::Arr(t) = tools else { panic!() };
    let f = dump_json(&parse_json(r#"{"name": "ns::f", "description": "NS\nown"}"#).unwrap());
    let mut sys = m(r#"{"role": "system", "content": "s"}"#);
    sys.tools = t;
    let p = encode(Vec::new(), vec![sys, m(r#"{"role": "user", "content": "u"}"#)], &Opts { v41: true, protect: true, thinking: false, drop_thinking: true, bos: true, effort_prompt: String::new() }).unwrap();
    assert!(p.contains(&format!("### Available Tool Schemas\n\n{f}\n\nYou MUST")), "{p}");
}

#[test]
fn parallel_calls_and_results_in_call_order() {
    let m = |j: &str| RMsg::from_json(&parse_json(j).unwrap(), true).unwrap();
    let msgs = vec![
        m(r#"{"role": "user", "content": "go"}"#),
        m(r#"{"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{\"n\": 1, \"s\": \"x\"}"}},
            {"id": "b", "type": "function", "function": {"name": "g", "arguments": {"ok": true}}}]}"#),
        m(r#"{"role": "tool", "tool_call_id": "b", "content": "second"}"#),
        m(r#"{"role": "tool", "tool_call_id": "a", "content": "first"}"#),
    ];
    let p = encode(Vec::new(), msgs, &Opts { v41: true, protect: true, thinking: true, drop_thinking: true, bos: true, effort_prompt: effort_text(75) }).unwrap();
    assert!(p.contains("<\u{ff5c}DSML\u{ff5c} invoke name=\"f\">\n<\u{ff5c}DSML\u{ff5c} parameter name=\"n\" string=\"false\">1</\u{ff5c}DSML\u{ff5c} parameter>\n<\u{ff5c}DSML\u{ff5c} parameter name=\"s\" string=\"true\">x</\u{ff5c}DSML\u{ff5c} parameter>\n</\u{ff5c}DSML\u{ff5c} invoke>\n<\u{ff5c}DSML\u{ff5c} invoke name=\"g\">"), "{p}");
    // two results, in the calls' order, in one user turn
    assert!(p.ends_with("<\u{ff5c}User\u{ff5c}><tool_result>first</tool_result>\n\n<tool_result>second</tool_result><\u{ff5c}Assistant\u{ff5c}><think>"), "{p}");
}

#[test]
fn replies_parse_into_parallel_tool_calls_in_both_dialects() {
    let d = "\u{ff5c}DSML\u{ff5c}";
    let v41 = format!("Let me check.\n\n<{d} calls>\n<{d} invoke name=\"get_weather\">\n<{d} parameter name=\"location\" string=\"true\">Beijing</{d} parameter>\n<{d} parameter name=\"days\" string=\"false\">3</{d} parameter>\n</{d} invoke>\n<{d} invoke name=\"now\">\n\n</{d} invoke>\n</{d} calls>");
    let (text, calls) = dsml_tool_calls(&v41);
    assert_eq!(text, "Let me check.");
    assert_eq!(calls, vec![ToolCall { name: "get_weather".into(), args: vec![("location".into(), "Beijing".into()), ("days".into(), "3".into())], ..Default::default() },
                           ToolCall { name: "now".into(), args: vec![], ..Default::default() }]);
    assert!(has_dsml_calls(&v41) && crate::tool_calls(&v41).1 == calls);
    let v4 = format!("<{d}tool_calls>\n<{d}invoke name=\"f\">\n<{d}parameter name=\"q\" string=\"true\">a\nb</{d}parameter>\n</{d}invoke>\n</{d}tool_calls>");
    assert_eq!(dsml_tool_calls(&v4), (String::new(), vec![ToolCall { name: "f".into(), args: vec![("q".into(), "a\nb".into())], ..Default::default() }]));
    // a call cut off before its closing tag is not a call
    let cut = format!("<{d} calls>\n<{d} invoke name=\"f\">\n<{d} parameter name=\"q\" string=\"true\">x</{d} parameter>");
    assert!(dsml_tool_calls(&cut).1.is_empty());
    assert_eq!(dsml_tool_calls("no calls here"), ("no calls here".to_string(), vec![]));
}

#[test]
fn what_the_reference_writes_for_a_call_parses_back() {
    // the first assistant turn of case 1: the reference's own text for a call
    let (input, want) = V41[0];
    let _ = input;
    let start = want.find("</think>\n\n<\u{ff5c}DSML").unwrap() + "</think>".len();
    let end = want[start..].find("<\u{ff5c}end").unwrap() + start;
    let (text, calls) = dsml_tool_calls(&want[start..end]);
    assert_eq!(text, "");
    assert_eq!(calls, vec![ToolCall { name: "get_weather".into(), args: vec![("location".into(), "Beijing".into()), ("unit".into(), "celsius".into())], ..Default::default() }]);
}

/// DeepSeek-V4.1's prompt without tools is the tool-free one as it was (deepseek4_chat), byte for byte; with tools,
/// tool calls or tool results it is the reference encoder
#[test]
fn deepseek41_chat_is_the_old_prompt_without_tools() {
    let calls = [ToolCall { name: "f".into(), args: vec![("a".into(), "1".into())], ..Default::default() }];
    let convs: Vec<Vec<Message>> = vec![
        vec![Message { role: "user", content: "hi", ..Default::default() }],
        vec![Message { role: "system", content: "S", ..Default::default() }, Message { role: "user", content: "q1", ..Default::default() },
             Message { role: "assistant", content: "<think>r</think>a1", ..Default::default() }, Message { role: "user", content: "q2", ..Default::default() }],
        vec![Message { role: "user", content: "a", ..Default::default() }, Message { role: "user", content: "b", ..Default::default() }],
    ];
    for m in &convs {
        for e in [Effort::Off, Effort::Default, Effort::Low, Effort::Medium, Effort::High, Effort::Max] {
            assert_eq!(crate::deepseek41_chat(m, e, &[]), crate::deepseek4_chat(m, e, &[]), "{e:?}");
        }
    }
    let tool = "{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"type\": \"object\", \"properties\": {\"a\": {\"type\": \"integer\"}}}}}".to_string();
    let p = crate::deepseek41_chat(&convs[0], Effort::Low, std::slice::from_ref(&tool));
    assert!(p.contains("## Tools") && p.contains("<\u{ff5c}DSML\u{ff5c} calls>"), "{p}");
    let with = [Message { role: "user", content: "go", ..Default::default() }, Message { role: "assistant", content: "", calls: &calls, ..Default::default() },
                Message { role: "tool", content: "done", ..Default::default() }];
    let p = crate::deepseek41_chat(&with, Effort::High, &[]);
    assert!(p.contains("<tool_result>done</tool_result>") && p.contains("<\u{ff5c}DSML\u{ff5c} invoke name=\"f\">"), "{p}");
}

/// Rule 1 (prompt caching) with tools: the turns' prompts are prefixes of each other up to the last user turn
#[test]
fn tool_conversations_keep_a_stable_prefix_across_turns() {
    let tool = "{\"type\": \"function\", \"function\": {\"name\": \"weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}}".to_string();
    let calls = [ToolCall { name: "weather".into(), args: vec![("city".into(), "Paris".into())], ..Default::default() }];
    let u = |c| Message { role: "user", content: c, ..Default::default() };
    let t1 = vec![Message { role: "system", content: "Be brief.", ..Default::default() }, u("Weather?")];
    let mut t2 = t1.iter().map(|m| Message { role: m.role, content: m.content, ..Default::default() }).collect::<Vec<_>>();
    t2.push(Message { role: "assistant", content: "", reasoning: Some("call it"), calls: &calls, ..Default::default() });
    t2.push(Message { role: "tool", content: "sunny", ..Default::default() });
    t2.push(Message { role: "assistant", content: "Sunny.", reasoning: Some("done"), ..Default::default() });
    t2.push(u("And Rome?"));
    for e in [Effort::Low, Effort::High] {
        let p1 = crate::deepseek41_chat(&t1, e, std::slice::from_ref(&tool));
        let p2 = crate::deepseek41_chat(&t2, e, std::slice::from_ref(&tool));
        let at = p1.rfind("<\u{ff5c}User\u{ff5c}>").unwrap();
        assert!(p2.starts_with(&p1[..at]), "{e:?}\n{p1}\n{p2}");
    }
}
