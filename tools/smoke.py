"""Offline localhost tests. Never execute generated code or tool calls."""
import json
import sys
import urllib.request
from pathlib import Path

out = Path(__file__).resolve().parent / 'results'
out.mkdir(exist_ok=True)
base = 'http://127.0.0.1:8732/v1/'
model = 'nemochonk-nano'


def chat(name, messages, **opts):
    body = dict(model=model, temperature=0, max_tokens=384, reasoning_effort='low', messages=messages, **opts)
    req = urllib.request.Request(base+'chat/completions', data=json.dumps(body).encode(), headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=600) as response:
        result = json.load(response)
    (out / (name+'.json')).write_text(json.dumps(result, indent=2)+'\n')
    choice = result['choices'][0]
    message = choice['message']
    t = result['timings']
    print(name, choice['finish_reason'], 'prompt', t['prompt_n'], 'generated', t['predicted_n'],
          'tok/s: prefill %.2f decode %.2f' % (t['prompt_per_second'], t['predicted_per_second']),
          repr(message.get('content'))[:400], flush=True)
    return message


def user(text):
    return [{'role': 'user', 'content': text}]


def arithmetic():
    msg = chat('arithmetic', user('What is 17 times 23? Reply with just the number.'))
    assert '391' in msg['content']


def code():
    msg = chat('code', user('Write one line of Python defining a function named square that returns the square of its argument x. No markdown or commentary.'))
    assert 'def square(' in msg['content'] and 'return' in msg['content']


def tools():
    msgs = user('Use the lookup_bin tool to find the bin for part XK-71. Return only the bin code after the lookup.')
    tool = {'type': 'function', 'function': {'name': 'lookup_bin', 'description':'Find a part in the workshop', 'parameters': {'type':'object','properties':{'part':{'type':'string'}},'required':['part'],'additionalProperties':False}}}
    msg = chat('tools', msgs, tools=[tool])
    call, = msg['tool_calls']
    assert call['function']['name']=='lookup_bin' and json.loads(call['function']['arguments']) == {'part':'XK-71'}
    msgs += [msg, {'role':'tool','tool_call_id':call['id'],'content':'{"bin":"D-932"}'}]
    reply = chat('result', msgs, tools=[tool])
    assert 'D-932' in reply['content']


def retrieval():
    rows = [f'Item {i:04d}: bin {(i*473+211)%997:03d}.' for i in range(350)]
    rows[49] = 'Item 0049: bin HAWK-627.'
    msg = chat('retrieval', user('Here is the parts register.\n'+'\n'.join(rows)+'\nWhat is the exact bin for item 0049? Reply with just the bin.'))
    assert 'HAWK-627' in msg['content']


def long_context():
    rows = [f'Item {i:04d}: bin {(i*811+797)%997:03d}.' for i in range(3400)]
    rows[87] = 'Item 0087: bin PINE-253.'
    rows[1550] = 'Item 1550: bin OAK-814.'
    msg = chat('long_context', user('Look up parts in this inventory.\n'+'\n'.join(rows)+'\nGive the exact bin codes of items 0087 and 1550.'))
    assert all(code in msg['content'] for code in ('PINE-253', 'OAK-814'))


if __name__ == '__main__':
    tests = {f.__name__:f for f in (arithmetic, code, tools, retrieval, long_context)}
    for key in sys.argv[1:] or ('arithmetic', 'code', 'tools', 'retrieval'):
        tests[key]()
