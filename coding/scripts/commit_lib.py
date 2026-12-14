"""Shared pieces for commit-based training samples: tool schema, system prompt, diff -> edit_file calls, secret filter."""
import re
# rows whose text matches this are dropped, so credentials never end up in training data
SECRET = re.compile(r"(api[_-]?key|secret|token|password)\s*[:=]\s*['\"][A-Za-z0-9_\-]{16,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|hf_[A-Za-z]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY", re.I)
TOOLS = [
 {"type": "function", "function": {"name": "read_file", "description": "Read a file from the repository.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
 {"type": "function", "function": {"name": "edit_file", "description": "Replace one exact, unique occurrence of old_string with new_string in a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}}, "required": ["path", "old_string", "new_string"]}}},
 {"type": "function", "function": {"name": "write_file", "description": "Create or overwrite a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
 {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the repository root.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
SYS = "You are a coding agent working in a git repository. Use the tools to read files, make the change and verify it. Make minimal, correct edits that follow the existing code style."

def hunks_to_edits(old_text, new_text):
    """Turn a file change into edit_file calls: diff by line blocks with 2 lines of context, merged when close."""
    import difflib
    a, b = old_text.splitlines(keepends=True), new_text.splitlines(keepends=True)
    edits = []
    for grp in difflib.SequenceMatcher(None, a, b, autojunk=False).get_grouped_opcodes(2):
        i1, i2, j1, j2 = grp[0][1], grp[-1][2], grp[0][3], grp[-1][4]
        old, new = "".join(a[i1:i2]), "".join(b[j1:j2])
        while old and old_text.count(old) > 1 and i1 > 0:   # widen until unique
            i1 -= 1; j1 -= 1; old, new = "".join(a[i1:i2]), "".join(b[j1:j2])
        if old_text.count(old) != 1: return None
        edits.append((old, new))
    return edits

