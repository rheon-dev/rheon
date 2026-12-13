"""Print a module's code with each function's docstring replaced by one line giving its length,
so the builders' plumbing can be read apart from their prose. Line numbers are the file's own."""
import ast, pathlib, sys
path = pathlib.Path(sys.argv[1])
src = path.read_text()
lines = src.splitlines()
tree = ast.parse(src)
skip = {}
for node in ast.walk(tree):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
        body = node.body
        if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
            d = body[0]
            if d.end_lineno - d.lineno >= 6:
                skip[d.lineno] = d.end_lineno
i = 1
while i <= len(lines):
    if i in skip:
        print(f"{i:5d}  <docstring, {skip[i] - i + 1} lines>")
        i = skip[i] + 1
        continue
    print(f"{i:5d}  {lines[i-1]}")
    i += 1
