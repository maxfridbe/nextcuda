#!/usr/bin/env python3
"""template.py MODEL.gguf: the file's own chat template (jinja2, with transformers' settings) over the conversations of nextcuda_tok's `lings_template`
test, printed as Rust would print them; and the same as the test expects them. Needs jinja2."""
import json, struct, sys
import jinja2, jinja2.sandbox
def template(p):
    f = open(p, 'rb'); f.read(8)
    rd = lambda c: struct.unpack('<' + c, f.read(struct.calcsize(c)))[0]
    rs = lambda: f.read(rd('Q')).decode('utf-8', 'replace')
    T = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    def val(t):
        if t == 8: return rs()
        if t == 9:
            a, n = rd('I'), rd('Q'); return [val(a) for _ in range(n)]
        return rd(T[t])
    rd('Q')
    for _ in range(rd('Q')):
        k = rs(); v = val(rd('I'))
        if k == 'tokenizer.chat_template': return v
env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols'])
env.filters['tojson'] = lambda x, ensure_ascii=False, indent=None: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent)
def stop(m): raise jinja2.exceptions.TemplateError(m)
env.globals['raise_exception'] = stop
t = env.from_string(template(sys.argv[1]))
u = lambda c: {'role': 'user', 'content': c}
r = lambda m, think, tools=None: t.render(messages=m, enable_thinking=think, tools=tools, add_generation_prompt=True)
calls = [{'id': 'c1', 'function': {'name': 'f', 'arguments': {'a': 1, 'b': 'x y'}}}, {'id': 'c2', 'function': {'name': 'g', 'arguments': {}}}]
E = '<|role_end|>'
got = [r([u('Hi')], False),
       r([{'role': 'system', 'content': 'Be brief.'}, u('Hi'), {'role': 'assistant', 'content': 'Hello.', 'reasoning_content': '\nA greeting.\n'}, u('Bye')], True),
       r([u('Go'), {'role': 'assistant', 'content': 'Looking.\n', 'tool_calls': calls}, {'role': 'tool', 'content': 'two', 'tool_call_id': 'c2'}, {'role': 'tool', 'content': 'one', 'tool_call_id': 'c1'}], False, [{'name': 'f'}])]
turn = '\n<tool_call>f\n<arg_key>a</arg_key>\n<arg_value>1</arg_value>\n<arg_key>b</arg_key>\n<arg_value>x y</arg_value>\n</tool_call>\n<tool_call>g\n</tool_call>'
ok = [got[0] == f'<role>SYSTEM</role>detailed thinking off{E}<role>HUMAN</role>Hi{E}<role>ASSISTANT</role>\n<think></think>',
      got[1] == f'<role>SYSTEM</role>Be brief.\ndetailed thinking on{E}<role>HUMAN</role>Hi{E}<role>ASSISTANT</role>\n<think>A greeting.</think>Hello.{E}<role>HUMAN</role>Bye{E}<role>ASSISTANT</role>\n<think>',
      got[2].startswith('<role>SYSTEM</role># Tools\n\nYou may call') and '<tools>\n{"name": "f"}\n</tools>' in got[2] and f'</tool_call>\ndetailed thinking off{E}' in got[2]
      and got[2].endswith(f'<role>ASSISTANT</role>\n<think></think>Looking.{turn}{E}<role>OBSERVATION</role>\n<tool_response>\none\n</tool_response>\n<tool_response>\ntwo\n</tool_response>{E}<role>ASSISTANT</role>\n<think></think>')]
for g, o in zip(got, ok): print('as the test has it' if o else 'DIFFERENT', repr(g)[:3000])
sys.exit(0 if all(ok) else 1)
