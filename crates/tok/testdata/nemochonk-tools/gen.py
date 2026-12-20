# Renders cases.json with the template (Hugging Face's environment: tojson as json.dumps, trim/lstrip blocks)
# into expected/<name>.txt. Run: python gen.py (needs jinja2).
import json, os, sys
import jinja2
here = os.path.dirname(os.path.abspath(__file__))
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
def raise_exception(m): raise jinja2.exceptions.TemplateError(m)
env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
env.globals["raise_exception"] = raise_exception
t = env.from_string(open(os.path.join(here, "template.jinja")).read())
os.makedirs(os.path.join(here, "expected"), exist_ok=True)
for c in json.load(open(os.path.join(here, "cases.json"))):
    out = t.render(messages=c["messages"], tools=c["tools"] or None, reasoning_effort=c["effort"], bos_token="<s>", eos_token="</s>")
    open(os.path.join(here, "expected", c["name"] + ".txt"), "w").write(out)
    print(c["name"], len(out))
