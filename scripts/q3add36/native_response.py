"""Separate Qwen3 reasoning from visible content before OpenHands processes the response."""
import json
from openhands.core.exceptions import FunctionCallValidationError
def split_reply(raw):
    start='<think>';end='</think>';tag='<tool_call>'
    text=raw.lstrip()
    if text.startswith(start):text=text[len(start):]
    reasoning,closed,answer=text.partition(end)
    if not closed:
        cut=text.find(tag)
        if cut<0:return text.strip('\n'),'',[]
        reasoning,answer=text[:cut],text[cut:]
    reasoning=reasoning.strip('\n');answer=answer.lstrip('\n')
    begin=answer.find(tag)
    if begin<0:return reasoning,answer.strip(),[]
    prose=answer[:begin].strip();remaining=answer[begin:];calls=[];decode=json.JSONDecoder()
    while remaining:
        if not remaining.startswith(tag):raise FunctionCallValidationError('Unexpected text outside a tool call after a function call.')
        data=remaining[len(tag):].lstrip()
        try:v,consumed=decode.raw_decode(data)
        except ValueError as e:raise FunctionCallValidationError('Invalid JSON tool call: '+str(e)) from e
        after=data[consumed:].lstrip()
        if not after.startswith('</tool_call>'):raise FunctionCallValidationError('Tool call is missing its closing tag.')
        if not isinstance(v,dict) or not isinstance(v.get('name'),str) or not isinstance(v.get('arguments'),dict):
            raise FunctionCallValidationError('A tool call requires a function name and an arguments object.')
        calls.append(v);remaining=after[len('</tool_call>'):].lstrip()
    return reasoning,prose,calls
