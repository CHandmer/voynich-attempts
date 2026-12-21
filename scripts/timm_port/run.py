"""CLI for the Python port of Timm & Schinner's SelfCitationTextgenerator.

Usage (from scripts/):
    python -m timm_port.run --conf conf.properties [--seed N] [--lines N]
        [--source-chooser page|position|random] [--out path] [--set key=value ...]

Reads a java.util.Properties file in the same format as the original conf.properties and
writes the same output format (commented header block + generated lines).
"""
import argparse
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "timm_port"

from timm_port.config import Config, load_properties  # noqa: E402
from timm_port.generator import SelfCitationTextGenerator  # noqa: E402
from timm_port import jcompat  # noqa: E402


def generate(props):
    """Run the generator for a dict of properties; returns (output_text, config, lines)."""
    cfg = Config(props)
    gen = SelfCitationTextGenerator(cfg)
    lines = gen.run()
    return cfg.render_output(lines), cfg, lines


def generate_min_tokens(props, min_tokens):
    """Smallest-ish text.lines_to_create whose genuine run yields >= min_tokens tokens.

    Output is an ordinary run with that lines_to_create (not a truncation). Runs with
    different lines_to_create share all lines except the last two or three (the end-of-text
    paragraph logic depends on lines_to_create), so a probe run locates the target.
    """
    p = dict(props)
    probe = int(min_tokens / 7) + 50
    while True:
        p["text.lines_to_create"] = str(probe)
        out, cfg, lines = generate(p)
        cum = 0
        hit = None
        for i, l in enumerate(lines):
            cum += len(l.split())
            if cum >= min_tokens:
                hit = i + 1
                break
        if hit is not None and hit + 3 < probe:
            break
        probe = int(probe * 1.3) + 10
    n = hit
    while True:
        p["text.lines_to_create"] = str(n)
        out, cfg, lines = generate(p)
        if sum(len(l.split()) for l in lines) >= min_tokens:
            return out, cfg, lines, p
        n += 1


def build_props(conf_path, seed=None, lines=None, source_chooser=None, overrides=()):
    text = Path(conf_path).read_text(encoding="latin-1")
    props = load_properties(text)
    if seed is not None:
        props["method.random"] = "pseudo"
        props["method.random.pseudo.seed"] = str(seed)
    if lines is not None:
        props["text.lines_to_create"] = str(lines)
    if source_chooser is not None:
        props["method.sourceChooser"] = source_chooser
    for kv in overrides:
        k, _, v = kv.partition("=")
        props[k.strip()] = v.strip()
    return props


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conf", required=True, help="properties file (conf.properties format)")
    ap.add_argument("--seed", type=int, help="override method.random.pseudo.seed (forces method.random=pseudo)")
    ap.add_argument("--lines", type=int, help="override text.lines_to_create")
    ap.add_argument("--tokens", type=int,
                    help="choose text.lines_to_create so the run has at least this many tokens (overrides --lines)")
    ap.add_argument("--source-chooser", choices=["page", "position", "random"], help="override method.sourceChooser")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override any property")
    ap.add_argument("--out", help="output path (default: stdout)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    props = build_props(a.conf, a.seed, a.lines, a.source_chooser, a.set)
    t0 = time.time()
    if a.tokens:
        out, cfg, lines, props = generate_min_tokens(props, a.tokens)
    else:
        out, cfg, lines = generate(props)
    dt = time.time() - t0
    if jcompat.TREEIFY_EVENTS:
        print("[timm_port] WARNING: a HashMap bin reached treeify size; Java iteration order "
              "is no longer guaranteed to match", file=sys.stderr)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(out, encoding="utf-8")
    else:
        sys.stdout.write(out)
    if not a.quiet:
        ntok = sum(len(l.split()) for l in lines)
        print(f"[timm_port] {len(lines)} lines (text.lines_to_create={props.get('text.lines_to_create')}), {ntok} tokens, seed={cfg.randomSeed}, "
              f"sourceChooser={props.get('method.sourceChooser')}, {dt:.2f}s"
              + (f" -> {a.out}" if a.out else ""), file=sys.stderr)


if __name__ == "__main__":
    main()
