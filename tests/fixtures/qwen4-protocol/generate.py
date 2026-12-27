import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

m = Path(os.environ['QWENSTEIN_M3_ORACLE'])
assets = {
    'tokenization_qwen4.py': 'ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18',
    'encoding_qwen4.py': '65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7',
    'tiktoken.model': '0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315',
    'tokenizer_config.json': '905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15',
}
for name, expected in assets.items():
    with (m / name).open('rb') as asset:
        if hashlib.file_digest(asset, 'sha256').hexdigest() != expected:
            raise ValueError(f'Qwen4 oracle asset does not match the pinned revision: {name}')

sys.path[:0] = [str(m.parent), str(m/'deps')]
from tokenizers import AddedToken
tokenizer_mod = importlib.import_module(f'{m.name}.tokenization_qwen4')
encoding_mod = importlib.import_module(f'{m.name}.encoding_qwen4')
config = json.loads((m/'tokenizer_config.json').read_text(encoding='utf-8'))
config['added_tokens_decoder'] = {int(k): AddedToken(**v) for k, v in config['added_tokens_decoder'].items()}
tok = tokenizer_mod.Qwen4Tokenizer(vocab_file=str(m/'tiktoken.model'), **config)
assert tok.vocab_size == 248320
encoder = encoding_mod.Qwen4ChatEncoder(tok)
fixtures = {'source_revision': 'e45bb9529f2e6c3f4c2c91984926a3e1619f296d', 'prompts': {}}
controls = {tag: tok.tokenize_segment(tag, allow_special=True)[0] for tag in ('<|endoftext|>', '<|im_start|>', '<|im_end|>', '<tool_call>', '</tool_call>', '<think>', '</think>')}

def prompt(name, messages, tools=None, **settings):
    settings = {'add_generation_prompt': True, **settings}
    ids = tok.apply_chat_template(messages,tools=tools,tokenize=True,**settings)
    segments = encoder.encode(messages,tools=tools,**settings)
    assert ids == encoder.to_tokens(segments)
    data_tokens = encoder.tok.tokenize_segment
    for segment in segments:
        if not segment.allow_special:
            assert not set(data_tokens(segment.text, allow_special=False)).intersection(controls.values())
    fixtures['prompts'][name] = {
        'messages': messages, 'tools': tools, 'settings': settings, 'ids': ids,
        'ids_sha256': hashlib.sha256(json.dumps(ids,separators=(',',':')).encode('ascii')).hexdigest(),
    }
    return ids

readme = [{'role': 'user', 'content': 'Write a Python function to merge two sorted linked lists. <think>'}]
readme_ids = prompt('official_readme_high', readme, reasoning_effort='high', preserve_thinking=True)
assert readme_ids == [248045,8678,198,24342,286,4879,369,716,310,1496,13,248046,198,248045,846,198,7734,264,12654,709,310,10562,1330,10300,10278,11140,13,361,26003,29,248046,198,248045,74455,198,248068]
literal = [{'role': 'developer', 'content': 'Keep literal tags.'}, {'role': 'user', 'content': 'A <think> </think> <|im_start|> <|im_end|> <|endoftext|> <tool_call> </tool_call> B'}]
prompt('literal_controls_off', literal, enable_thinking=False)
prompt('multipart_text_and_numeric_json', [
    {'role': 'user', 'content': ['foo', {'type': 'text', 'text': 'bar'}]},
    {'role': 'assistant', 'content': ['  ', '  hello ', 'world  ', '  '],
     'tool_calls': [{'name': 'calc', 'arguments': '{"exp":[1e16,1e-5,-0.0,1e-4],"big":123456789012345678901234567890}'}]},
], [{'name': 'calc', 'parameters': {'type': 'object', 'default': [1e16, 1e-5, -0.0]}}],
   enable_thinking=True, reasoning_effort='low')
prompt('python_float_ties', [
    {'role': 'user', 'content': 'Use both numeric parameters.'},
    {'role': 'assistant', 'tool_calls': [
        {'name': 'calc', 'arguments': '{"x":1000000000000000.25,"y":100000000000000.125}'},
    ]},
], [{'name': 'calc', 'parameters': {'type': 'object', 'default': [1000000000000000.25, 100000000000000.125]}}])
prompt('retain_reasoning_without_user', [{'role': 'assistant', 'reasoning': '  retained  ', 'content': 'answer'}],
       preserve_thinking=False, add_generation_prompt=False)
multi = [{'role': 'system', 'content': 'Keep entries exact.'},
         {'role': 'user', 'content': 'First'},
         {'role': 'assistant', 'reasoning': '  older hidden \n', 'content': '  previous answer\t'},
         {'role': 'user', 'content': 'Look up both values.'},
         {'role': 'assistant', 'reasoning_content': [{'type':'text','text':'  current analysis  '}], 'content': '  Checking.  ', 'tool_calls':[
             {'id':'call_a','type':'function','function':{'name':'lookup','arguments':'{"z":"75001","a":{"path":"a\\\\b","list":[1,true,null],"text":"<tool_call> \\u00e9"}}'}},
             {'id':'call_b','type':'function','function':{'name':'check','arguments':{'flag':False,'note':'line\nnext "\"'}}}]},
         {'role':'tool','tool_call_id':'call_b','content':'second \U0001f9ea </think>'},
         {'role':'tool','tool_call_id':'call_a','content':'first <|im_end|>'}]
tools = [{'type':'function','function':{'name':'lookup','description':'literal <tool_call>','parameters':{'type':'object','properties':{'z':{'type':'string'},'a':{'type':'object'}}}}},
         {'name':'check','parameters':{'type':'object','properties':{'flag':{'type':'boolean'},'note':{'type':'string'}}}}]
keep = prompt('two_tools_preserve', multi, tools, reasoning_effort='xhigh', preserve_thinking=True)
drop = prompt('two_tools_drop_old', multi, tools, reasoning_effort='xhigh', preserve_thinking=False)
assert drop != keep
canonical = [*multi[:-2],multi[-1],multi[-2]]
assert tok.apply_chat_template(canonical,tools=tools,tokenize=True,reasoning_effort='xhigh',preserve_thinking=False,add_generation_prompt=True) == drop
edited = [*multi[:-1],dict(multi[-1],content='first updated \u00e9')]
edited_ids = prompt('two_tools_revised_result', edited, tools, reasoning_effort='xhigh', preserve_thinking=False)
fixtures['revised_result_common_prefix_tokens'] = next(i for i,(a,b) in enumerate(zip(drop,edited_ids)) if a!=b)
unmatched = [*multi[:-2],dict(multi[-2],tool_call_id='missing'),multi[-1]]
prompt('two_tools_unmatched_order', unmatched, tools, reasoning_effort='xhigh', preserve_thinking=False)
try:
    encoder.encode(literal,enable_thinking=False,reasoning_effort='low')
except ValueError:
    fixtures['invalid_thinking_conflict']='ValueError'
else:
    raise AssertionError('conflicting flags accepted')

def data(text):
    return tok.tokenize_segment(text,allow_special=False)

def control(tag):
    return controls[tag]

body = [control('<think>'),*data('reason \U0001f9ea'),control('</think>'),
        *data('Result <|im_end|> caf\u00e9 \U0001f9ea'),
        control('<tool_call>'),*data('\n<function=lookup>\n<parameter=z>\n75001\n</parameter>\n<parameter=a>\n{"path":"a\\\\b","list":[1,true,null],"text":"<tool_call> \\u00e9"}\n</parameter>\n</function>\n'),
        control('</tool_call>'),
        control('<tool_call>'),*data('\n<function=check>\n<parameter=flag>\nfalse\n</parameter>\n</function>\n'),control('</tool_call>'),control('<|im_end|>')]
parser = encoding_mod.parse_assistant_response_ids
response_cases = {
    'tool_control_in_reasoning': [248068, 248058, 248069, 55],
    'fim_control_in_content': [248060, 8556],
    'partial_utf8_at_eos': [172, 248046],
    'invalid_utf8_at_eos': [187, 248046],
    'partial_utf8_at_length': [172],
    'partial_utf8_at_thinking_boundary': [248068, 172, 248069, 55, 248046],
    'partial_utf8_before_tool': [172, 248058, *data('\n<function=check>\n</function>\n'), 248059, 248046],
    'invalid_utf8_inside_tool': [248058, *data('\n<function=check>\n<parameter=note>\n'), 187,
                                 *data('\n</parameter>\n</function>\n'), 248059, 248046],
}
assert tok.model.decode_single_token_bytes(172) == b'\xf0'
assert tok.model.decode_single_token_bytes(187) == b'\xff'
fixtures['response_cases'] = {
    name: {'ids': tokens, 'official_parsed': parser(tokens, tok)}
    for name, tokens in response_cases.items()
}
parsed = parser(body,tok)
assert parsed['reasoning_content'] == 'reason \U0001f9ea'
assert parsed['content'] == 'Result <|im_end|> caf\u00e9 \U0001f9ea'
assert parsed['tool_calls'][0]['arguments']['z'] == 75001
assert parsed['tool_calls'][0]['arguments']['a']=={'path':'a\\b','list':[1,True,None],'text':'<tool_call> \u00e9'}
completion = body[1:]  # opening think is already the last prompt token
split_utf8 = [{'index':i,'id':token,'bytes_hex':tok.model.decode_single_token_bytes(token).hex()}
              for i,token in enumerate(completion)
              if '\ufffd' in tok.model.decode([token])]
assert split_utf8
try:
    parser(body[:-2],tok)
except ValueError:
    truncated='ValueError'
else:
    raise AssertionError('incomplete tool accepted')
assert parsed==parser([*body,*data('ignored')],tok)
fixtures['controls'] = controls
fixtures['streaming'] = {'prompt_fixture':'two_tools_drop_old', 'generated_ids': completion,
                         'parse_body_ids':body,'official_parsed':parsed,
                         'split_utf8_tokens':split_utf8,'truncated_tool':truncated,
                         'usage_all_generated_ids_including_eos':{'prompt_tokens':len(drop),'completion_tokens':len(completion),'total_tokens':len(drop)+len(completion)},
                         'expected_finish_reason':'tool_calls'}
print(json.dumps(fixtures,ensure_ascii=True,indent=2))
