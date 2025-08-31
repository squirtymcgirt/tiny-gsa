# configio.py (patched: inline help comments, compact scalars)
import argparse, os, sys
from typing import Dict, List, Iterable, Optional, Set, Tuple

try:
    import yaml  # type: ignore
except Exception:
    yaml = None


def add_yaml_cli(parser: argparse.ArgumentParser) -> None:
    grp = parser.add_argument_group("YAML Config I/O")
    grp.add_argument('--config', type=str, default=None,
                     help='Path to YAML config. Keys must match argparse dest names. CLI overrides YAML.')
    grp.add_argument('--write_config_template', type=str, default=None,
                     help='Write a full commented YAML template to this path, then exit.')
    grp.add_argument('--dump_resolved_config', type=str, default=None,
                     help='After parsing YAML+CLI, write the resolved arguments as YAML to this path, then exit.')


def _expand_env(x):
    if isinstance(x, str):
        return os.path.expandvars(os.path.expanduser(x))
    if isinstance(x, list):
        return [_expand_env(y) for y in x]
    if isinstance(x, dict):
        return {k: _expand_env(v) for k, v in x.items()}
    return x


def _flatten(d: dict) -> dict:
    if not isinstance(d, dict):
        raise TypeError("YAML must be a mapping at top level")
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(v)
        else:
            out[k] = v
    return out


def _actions_by_dest(parser: argparse.ArgumentParser) -> Dict[str, argparse.Action]:
    return {a.dest: a for a in parser._actions if getattr(a, 'option_strings', None)}


def _config_to_argv(cfg: dict, parser: argparse.ArgumentParser) -> List[str]:
    argv: List[str] = []
    actions = _actions_by_dest(parser)
    for key, val in cfg.items():
        dest = key.replace('-', '_')
        action = actions.get(dest)
        if action is None:
            print(f"[config] warning: unknown option: {key}")
            continue
        opt = action.option_strings[0]
        if isinstance(action, argparse._StoreTrueAction):
            if bool(val):
                argv.append(opt)
            continue
        if dest == 'betas' and isinstance(val, (list, tuple)):
            val = ','.join(str(x) for x in val)
        argv.extend([opt, str(val)])
    return argv


# ---------- Compact, pretty YAML helpers ----------

def _yaml_scalar(value) -> str:
    """
    Serialize a value compactly for a single-line template entry.
    - Uses PyYAML when available.
    - Ensures sequences render in flow style: [a, b] (single line).
    - Avoids end-of-document markers ('...').
    """
    if yaml is not None:
        if isinstance(value, (list, tuple)):
            s = yaml.safe_dump(
                list(value),
                default_flow_style=True,   # single line for sequences
                sort_keys=False,
                explicit_end=False,
            )
        else:
            s = yaml.safe_dump(
                value,
                default_flow_style=False,
                sort_keys=False,
                explicit_end=False,
            )
        s = s.strip()
        # Some PyYAML versions can still append '...\n' in edge cases—remove it.
        if s.endswith("\n...\n") or s.endswith("\n..."):
            s = s.split("\n...")[0].rstrip()
        # Keep to a single line
        if "\n" in s:
            s = " ".join(s.split())
        return s

    # Fallback (no PyYAML): quote strings sanely; render lists as [a, b]
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_yaml_scalar(v) for v in value) + "]"
    # strings
    needs_quotes = any(ch in str(value) for ch in [':', '#', '{', '}', '[', ']', ',', ' ', '\\'])
    return f'"{value}"' if needs_quotes else str(value)


def _default_for_template(action: argparse.Action):
    if getattr(action, 'required', False):
        return "REQUIRED"
    return action.default


def _inline_help(a: argparse.Action) -> Optional[str]:
    """
    Build a compact inline help string (no leading '#').
    Example: "Path to tokenizer JSON" or "scheduler (choices: ['cosine','onecycle','constant'])"
    """
    parts: List[str] = []
    if a.help:
        parts.append(a.help.strip())
    if getattr(a, 'choices', None):
        # keep it compact; no spaces after commas
        ch = ",".join(str(x) for x in a.choices)
        parts.append(f"(choices: [{ch}])")
    if not parts:
        return None
    return " ".join(parts)


def write_yaml_template(
    parser: argparse.ArgumentParser,
    path: str,
    template_sections: Optional[List[Tuple[str, Iterable[str]]]] = None,
    default_uncomment: Optional[Set[str]] = None,
) -> None:
    """
    Write a compact, commented YAML template.
    - Uses parser defaults only (no user args).
    - No blank lines between keys; single blank line between sections.
    - Puts each option's description inline on the same line as the key,
      separated by '  # ' so the comment persists when the key is uncommented.
    """
    actions = _actions_by_dest(parser)
    default_uncomment = default_uncomment or set()

    header = [
        "# Training config (YAML) — uncomment what you want to use.",
        "# Notes:",
        "#  - Keys match CLI flags (dest names).",
        "#  - CLI always overrides YAML.",
        "#  - Values support ~ and $ENV expansion.",
        "",
    ]
    lines: List[str] = list(header)

    def emit_key(k: str):
        a = actions.get(k)
        if not a:
            return
        val = _yaml_scalar(_default_for_template(a))
        prefix = '' if ((k in default_uncomment) or getattr(a, 'required', False)) else '# '
        cmt = _inline_help(a)
        if cmt:
            lines.append(f"{prefix}{k}: {val}  # {cmt}")
        else:
            lines.append(f"{prefix}{k}: {val}")

    def emit_section(title: str, keys: Iterable[str], first: bool):
        if not first:
            lines.append("")  # one blank line between sections
        lines.append(f"# --- {title} ---")
        for k in keys:
            emit_key(k)

    if template_sections:
        first = True
        for title, keys in template_sections:
            emit_section(title, keys, first)
            first = False
    else:
        # fallback: everything in parser order
        lines.append("# --- All options ---")
        for a in parser._actions:
            if not getattr(a, 'option_strings', None):
                continue
            if any(s in ('-h', '--help') for s in a.option_strings):
                continue
            emit_key(a.dest)

    content = "\n".join(lines).rstrip() + "\n"
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)


def dump_resolved_yaml(args: argparse.Namespace, path: str) -> None:
    if yaml is None:
        print("[fatal] --dump_resolved_config requires PyYAML. Try: pip install pyyaml", file=sys.stderr)
        sys.exit(2)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(vars(args), f,
                       sort_keys=False, default_flow_style=False,
                       allow_unicode=True, indent=2)


def parse_args_with_yaml(
    parser: argparse.ArgumentParser,
    template_sections: Optional[List[Tuple[str, Iterable[str]]]] = None,
    default_uncomment: Optional[Set[str]] = None,
) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config', type=str)
    pre.add_argument('--write_config_template', type=str)
    pre.add_argument('--dump_resolved_config', type=str)
    pre_known, remaining = pre.parse_known_args()

    if pre_known.write_config_template:
        write_yaml_template(
            parser=parser,
            path=pre_known.write_config_template,
            template_sections=template_sections,
            default_uncomment=default_uncomment,
        )
        print(f"[config] wrote template → {pre_known.write_config_template}")
        sys.exit(0)

    if pre_known.config:
        if yaml is None:
            print("[fatal] --config requires PyYAML. Try: pip install pyyaml", file=sys.stderr)
            sys.exit(2)
        with open(pre_known.config, 'r', encoding='utf-8') as f:
            raw = yaml.safe_load(f) or {}
        flat = _flatten(_expand_env(raw))
        cfg_argv = _config_to_argv(flat, parser)
        args = parser.parse_args(cfg_argv + remaining)
    else:
        args = parser.parse_args()

    if pre_known.dump_resolved_config:
        dump_resolved_yaml(args, pre_known.dump_resolved_config)
        print(f"[config] wrote resolved → {pre_known.dump_resolved_config}")
        sys.exit(0)

    return args
