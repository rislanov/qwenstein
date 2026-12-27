"""Tool-call scoring and schema checks."""

from decimal import Decimal, InvalidOperation
import json


def unique_json(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("duplicate JSON key")
    return result


def invalid_constant(value):
    raise ValueError(f"non-finite JSON constant {value}")


TYPES = {"object": (dict,), "array": (list,), "string": (str,), "integer": (int, Decimal),
         "number": (int, Decimal), "boolean": (bool,), "null": (type(None),)}
KEYWORDS = {"type", "properties", "additionalProperties", "required", "items", "description"}


def validate(value, schema):
    kind = schema["type"]
    if type(value) not in TYPES[kind]:
        return False
    if isinstance(value, Decimal):
        if not value.is_finite() or (kind == "integer" and value != value.to_integral_value()):
            return False
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        if not set(schema.get("required", ())) <= value.keys():
            return False
        for name, item in value.items():
            if name in properties:
                if not validate(item, properties[name]):
                    return False
            elif schema.get("additionalProperties") is False:
                return False
    if isinstance(value, list) and "items" in schema:
        return all(validate(item, schema["items"]) for item in value)
    return True


def check_schema(schema):
    if set(schema) - KEYWORDS or schema.get("type") not in TYPES:
        raise ValueError(f"unsupported panel schema {schema}")
    for child in schema.get("properties", {}).values():
        check_schema(child)
    if "items" in schema:
        check_schema(schema["items"])


def score(step, arm):
    response = arm.get("reply")
    if not response:
        return "missing response"
    if response["finish_reason"] == "length":
        return "response exhausted token budget"
    response = response["message"]
    calls = response.get("tool_calls") or []
    expected = step["expected"]
    text = response.get("content") or ""
    names = expected.get("tools")
    count = len(names) if names is not None else expected["tool_count"]
    if count == 0:
        return None if text.strip() and not calls else "expected text"
    if len(calls) != count or (step["family"] == "m21" and text.strip()):
        return "expected tool response"
    schemas = {entry["function"]["name"]: entry["function"]["parameters"]
               for entry in step["request"]["tools"]}
    arguments = []
    for index, call in enumerate(calls):
        function = call["function"]
        name = function["name"]
        if name not in schemas or (names is not None and name != names[index]):
            return "wrong tool name or order"
        try:
            value = json.loads(function["arguments"], object_pairs_hook=unique_json,
                               parse_constant=invalid_constant, parse_float=Decimal)
        except (ValueError, TypeError, InvalidOperation):
            return "invalid JSON arguments"
        if not validate(value, schemas[name]):
            return "arguments violate schema"
        arguments.append(value)
    if "arguments" in expected and arguments != [expected["arguments"]]:
        return "wrong extraction value"
    return None
