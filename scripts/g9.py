"""Reproduce the G9 128K chain using the frozen prompt dimensions."""

import json


def tool(name, fields):
    return {"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": {field: {"type": "string"} for field in fields},
        "required": list(fields), "additionalProperties": False,
    }}}


def chain_bytes():
    """Return the exact bytes pinned for the G9 chain in inputs.lock.json."""
    # The pinned tokenizer yields the target length with one padding item.
    count = 7449
    tags = {"early": "Q7N-133-ALDER", "middle": "V5K-802-FIR", "late": "D3M-069-ASH"}
    filler = "Inventoried archive crate. Record available for inspection. No change logged.\n"
    splits = [count // 16, count * 7 // 16, count * 7 // 16]
    text = ("Inventory archive. Preserve exact tag spelling.\n"
            + "".join(filler * size + f"Registry {field} tag is {tag}.\n"
                      for (field, tag), size in zip(tags.items(), splits, strict=True))
            + filler * (count - sum(splits)) + " Padding: item\n\n"
            + "Read the three registry tags and call registry_tags exactly once with their values. "
              "No explanation before the call. After the first tool returns, call confirm_registry "
              "with the receipt from that result. After the second tool returns, follow its final instruction.")
    request = {
        "model": "qwen4-local", "messages": [{"role": "user", "content": text}],
        "tools": [tool("registry_tags", tags), tool("confirm_registry", ("receipt",))],
        "temperature": 0, "seed": 0, "max_tokens": 192, "chat_template_kwargs": {"enable_thinking": False},
    }
    fixture = {"request": request, "n": 126976,
               "sha256": "7cb4277e3a62351aea28203c00d7b5599813ca41936923f377067eb4d0f98675"}
    return json.dumps(fixture, indent=2).replace("\n", "\r\n").encode("utf-8") + b"\r\n"
