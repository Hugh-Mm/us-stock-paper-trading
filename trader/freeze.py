"""规则冻结：给两套账户的规则和程序存一份指纹，每轮自动核对，网页显示结果（用户 2026-12-24 要求“最后检查一次。然后冻结”）。

    python -m trader.freeze              # 核对：一致就输出一句话，不一致就列出哪里变了
    python -m trader.freeze save 原因    # 重新存：只在修错，或者用户同意改规则时用，原因会记进 freeze.json

空行、整行注释和说明文字的改动不算。
"""
import ast
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ("rules", "compare", "strategy", "account", "run", "market")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def spoken(node):
    """说明文字占的行号。"""
    body = getattr(node, "body", None)
    if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0].value, "value", None), str):
        return range(body[0].lineno, body[0].end_lineno + 1)
    return ()


def prints(root=ROOT):
    """{名称: 指纹}：config.json 的每一项，和程序里每个常量、函数、类。"""
    out = {f"config.json {k}": digest(json.dumps(v)) for k, v in json.loads((root / "config.json").read_text("utf-8")).items()}
    for name in CODE:
        text = (root / "trader" / f"{name}.py").read_text("utf-8")
        lines, tree = text.splitlines(), ast.parse(text)
        silent = {n for node in ast.walk(tree) for n in spoken(node)} | {n for n, line in enumerate(lines, 1) if not line.strip() or line.lstrip().startswith("#")}
        for node in tree.body:
            kept = [lines[n - 1].rstrip() for n in range(node.lineno, node.end_lineno + 1) if n not in silent]
            if kept:
                out[f"{name}.py {getattr(node, 'name', None) or kept[0].split(' = ')[0]}"] = digest("\n".join(kept))
    return out


def status(root=ROOT):
    """{"since", "until", "changed": [和冻结时不同的地方]}；没有冻结过时返回 None。"""
    path = root / "freeze.json"
    if not path.exists():
        return None
    old = json.loads(path.read_text("utf-8"))
    new = prints(root)
    return {"since": old["since"], "until": old["until"], "changed": sorted(k for k in {*old["prints"], *new} if old["prints"].get(k) != new.get(k))}


def save(why, root=ROOT):
    path = root / "freeze.json"
    old = json.loads(path.read_text("utf-8")) if path.exists() else {"since": "2026-12-24", "until": "2027-06-22", "log": [], "prints": None}
    changed = status(root)["changed"] if old["prints"] else []
    log = [*old["log"], {"day": date.today().isoformat(), "why": why, "changed": changed}]
    path.write_text(json.dumps({**old, "log": log, "prints": prints(root)}, ensure_ascii=False, indent=1) + "\n", "utf-8")


def report():
    """给 GitHub 的运行日志看：不一致时输出警告，不中断运行。"""
    now = status()
    if now and now["changed"]:
        print("::warning::规则和冻结时不一样：" + "、".join(now["changed"]))
    return now


if __name__ == "__main__":
    if sys.argv[1:2] == ["save"]:
        if not sys.argv[2:]:
            sys.exit("要写原因：python -m trader.freeze save 原因")
        save(" ".join(sys.argv[2:]))
    now = status()
    print("还没有冻结" if not now else f"规则冻结到 {now['until']}：" + ("和冻结时一致" if not now["changed"] else "和冻结时不一样\n  " + "\n  ".join(now["changed"])))
