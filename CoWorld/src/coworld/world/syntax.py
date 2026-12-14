"""Check generated ES modules without executing them."""
import re
import subprocess
import unicodedata

from ..workspace import Failure, digest, write


def _replace_digits(source, diagnostic):
    # V8 can emit just the indentation (no caret) for an illegal character.
    lines = diagnostic.splitlines()
    if len(lines) < 4:
        return None
    is_illegal = "SyntaxError: Invalid or unexpected token" in lines
    is_leading_dot = "SyntaxError: Unexpected token '.'" in lines
    if not (is_illegal or is_leading_dot):
        return None
    match = re.fullmatch(r"\[stdin\]:(\d+)", lines[0])
    if not match or not re.fullmatch(r"[ \t]*\^*", lines[2]):
        return None
    number = int(match[1])
    rows = re.split(r"(\r\n|[\n\r\u2028\u2029])", source)
    index = 2 * (number - 1)
    if not 0 <= index < len(rows) or rows[index] != lines[1]:
        return None
    line = rows[index]
    column = len(lines[2].rstrip("^"))
    # Refuse ambiguous positions (UTF-16 surrogate pairs or clipped lines).
    if len(line.encode("utf-16-le")) != 2 * len(line):
        return None
    if is_leading_dot:
        if not (column < len(line) and line[column] == "." and re.search(r"(?:^|[^\w$.])$", line[:column])):
            return None
        column += 1
    else:
        before_ok = (
            re.search(r"(?<![\w$.])(?:[0-9]+\.[0-9]*|\.[0-9]*|[0-9]+)$", line[:column])
            or re.search(r"(?:^|[^\w$.])$", line[:column])
        )
        if not before_ok:
            return None
    digits = re.match(r"\d+(?![\w$])", line[column:])
    if not digits or digits[0].isascii():
        return None
    if any(unicodedata.category(c) != "Nd" for c in digits[0]):
        return None
    ascii_digits = "".join(str(unicodedata.decimal(c)) for c in digits[0])
    rows[index] = line[:column] + ascii_digits + line[column + len(digits[0]):]
    return "".join(rows), dict(line=number, column=column + 1, before=digits[0], after=ascii_digits)


def check_module(source, audit):
    original = source
    changes = []
    diagnostics = []
    while True:
        try:
            result = subprocess.run(
                ["node", "--input-type=module", "--check"], input=source,
                capture_output=True, encoding="utf-8", timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            write(audit, dict(status="tool_error", stderr=str(exc)))
            raise Failure("tool_error", str(exc)[:500]) from exc
        if result.returncode == 0:
            error = "" if "export function build(" in source else "Missing export function build("
            break
        error = result.stderr.strip()
        diagnostics.append(error)
        if not re.search(r"(?m)^SyntaxError:", error):
            write(audit, dict(status="tool_error", stderr=error))
            raise Failure("tool_error", error[:500] or "Node syntax checker unavailable")
        fix = _replace_digits(source, error) if len(changes) < 8 else None
        if not fix:
            break
        source, change = fix
        changes.append(change)
    write(audit, dict(status="invalid" if error else "pass", diagnostics=diagnostics,
                      error=error, changes=changes, input_sha256=digest(original.encode()),
                      output_sha256=digest(source.encode()), source=source))
    return source, error
