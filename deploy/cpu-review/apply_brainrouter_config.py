#!/usr/bin/env python3
"""Make the cloud and review fallback chains Synthetic -> DeepInfra -> CPU.

Edits brainrouter YAML files in place (comments kept; idempotent):
- appends `cloud/cpu/<model>` as the last member of `review.fallback_chain`
  and `cloud.fallback_chain`;
- sets `review.allow_local_fallback` and `cloud.local_fallback` to false, so
  neither chain falls through to the resident (Crucible) engine any more.
  Seat traffic on the `local` model still fails over to the cloud chain.
Usage: apply_brainrouter_config.py [--check] <cpu-model-id> <yaml>...
Refuses (changing nothing) unless every file ends up as exactly that chain.
"""
import os, re, sys

NOTE = ("  # {date}: Jerome - chat and review fall through Synthetic -> DeepInfra ->\n"
        "  # the on-demand CPU engine (cloud/cpu, ik_llama.cpp); Crucible is not in\n"
        "  # this chain. Revert: ~/.local/bin/brainrouter-config-rollback.sh\n")


def section(lines, name):
    start = next(i for i, l in enumerate(lines) if l.rstrip() == f"{name}:")
    end = next((i for i in range(start + 1, len(lines)) if lines[i] and not lines[i][0].isspace() and not lines[i].startswith("#")), len(lines))
    return start, end


def check(text, member):
    """ValueError unless both chains parse as DeepInfra hop(s) then exactly
    `member`, with local fallback off (what the daemon will read)."""
    import yaml

    class Strict(yaml.SafeLoader):
        pass

    def mapping(loader, node):
        keys = [loader.construct_object(k) for k, _ in node.value]
        dupes = sorted({k for k in keys if keys.count(k) > 1}, key=str)
        if dupes:
            raise ValueError(f"duplicate keys {dupes} (Brainrouter refuses to load them)")
        return loader.construct_mapping(node)

    Strict.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    doc = yaml.load(text, Loader=Strict) or {}
    # The daemon refuses a chain that contains the triage route (config.rs).
    triage = {"cloud/triage"}
    if isinstance((doc.get("cloud") or {}).get("triage_model"), str):
        triage.add(doc["cloud"]["triage_model"].strip())
    for name, flag in (("review", "allow_local_fallback"), ("cloud", "local_fallback")):
        section = doc.get(name) or {}
        chain = section.get("fallback_chain") or []
        if not (len(chain) >= 2 and chain[-1] == member
                and all(deepinfra_hop(m) for m in chain[:-1])):
            raise ValueError(f"{name}.fallback_chain is not Synthetic -> DeepInfra -> {member}: {chain}")
        overlap = [m for m in chain if isinstance(m, str) and m.strip() in triage]
        if overlap:
            raise ValueError(f"{name}.fallback_chain contains the triage route {overlap} (Brainrouter refuses to load it)")
        if section.get(flag) is not False:
            raise ValueError(f"{name}.{flag} is {section.get(flag)!r}, not false")


def deepinfra_hop(hop, provider="deepinfra"):
    """`cloud/<provider>/<model>` with a model id the router binds to that
    provider (`roles::validate_model_id`): 1-512 printable non-space bytes, not an alias."""
    if not (isinstance(hop, str) and hop.startswith(f"cloud/{provider}/")):
        return False
    model = hop[len(f"cloud/{provider}/"):]
    # The router validates the whole `deepinfra/<model>` id.
    return (model and len(hop[len("cloud/"):].encode()) <= 512 and model.isprintable() and not any(c.isspace() for c in model)
            and model not in ("auto", "local", "cloud", "subs")
            and not model.startswith(("cloud/", "brainrouter/")))


def edit(text, member, date):
    """The edited text; ValueError (see `check`) if the result is not the approved chain."""
    lines = text.split("\n")
    for name, flag in (("review", "allow_local_fallback"), ("cloud", "local_fallback")):
        start, end = section(lines, name)
        chain = next(i for i in range(start, end) if lines[i].strip() == "fallback_chain:")
        last = chain
        while last + 1 < end and re.match(r"^\s+- ", lines[last + 1]):
            last += 1
        if not any(lines[i].strip() == f"- {member}" for i in range(chain + 1, last + 1)):
            if not any(re.match(r"^\s+- cloud/cpu/", lines[i]) for i in range(chain + 1, last + 1)):
                indent = re.match(r"^(\s+)- ", lines[last]).group(1) if last > chain else "    "
                lines.insert(last + 1, f"{indent}- {member}")
                end += 1
            else:
                for i in range(chain + 1, last + 1):
                    if re.match(r"^\s+- cloud/cpu/", lines[i]):
                        lines[i] = re.sub(r"cloud/cpu/\S+", member, lines[i])
        start, end = section(lines, name)
        idx = next(i for i in range(start, end) if re.match(rf"^\s+{flag}:", lines[i]))
        if not lines[idx].strip().endswith("false"):
            lines[idx] = re.sub(r":\s*\S+", ": false", lines[idx], count=1)
            lines.insert(idx, NOTE.format(date=date).rstrip("\n"))
    out = "\n".join(lines)
    check(out, member)
    return out


def main(argv):
    """[--check] <cpu-model-id> <yaml>...: every file is validated before any is written."""
    import datetime
    dry = argv[:1] == ["--check"]
    argv = argv[1:] if dry else argv
    member = f"cloud/cpu/{argv[0]}"
    if not deepinfra_hop(member, "cpu"):
        sys.exit(f"{argv[0]!r} is not a model id Brainrouter accepts; nothing changed")
    edits = []
    # A symlinked config is edited at its target, not replaced by a file.
    for path in dict.fromkeys(map(os.path.realpath, argv[1:])):
        text = open(path).read()
        try:
            edits.append((path, text, edit(text, member, datetime.date.today().isoformat())))
        except (ValueError, StopIteration) as error:
            sys.exit(f"{path}: {error or 'missing review/cloud fallback_chain or flag'}; nothing changed")
    if dry:
        for path, _, _ in edits:
            print(f"ok {path}")
        return
    changed = [(path, new) for path, text, new in edits if new != text]
    try:
        apply_all(changed)
    except OSError as error:
        sys.exit(str(error))
    for path, text, new in edits:
        print(f"{'updated' if new != text else 'unchanged'} {path}")


def apply_all(changed):
    """Stage every new file (written and fsynced) and keep each original as a
    hard link before replacing any, so a failure (a full disk included) rolls
    back by rename alone and never leaves the files half updated."""
    staged, kept, done = [], [], []
    try:
        for path, text in changed:
            tmp = f"{path}.cpu-review.tmp"
            staged.append(tmp)
            with open(tmp, "w") as f:
                os.fchmod(f.fileno(), os.stat(path).st_mode & 0o7777)
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            orig = f"{path}.cpu-review.orig"
            if os.path.lexists(orig):
                os.unlink(orig)
            os.link(path, orig)
            kept.append(orig)
        for path, _ in changed:
            os.replace(f"{path}.cpu-review.tmp", path)
            done.append(path)
    except OSError as error:
        stuck = []
        for path in done:
            try:
                os.replace(f"{path}.cpu-review.orig", path)
            except OSError:
                stuck.append(path)
        kept = [orig for orig in kept if orig[: -len(".cpu-review.orig")] not in stuck]
        if stuck:
            raise OSError(f"{error}; NOT restored (originals kept as <file>.cpu-review.orig): {', '.join(stuck)}") from error
        raise OSError(f"{error}; every file restored") from error
    finally:
        for leftover in staged + kept:
            # Best effort: a cleanup failure must not mask the rollback report.
            try:
                if os.path.lexists(leftover):
                    os.unlink(leftover)
            except OSError as error:
                print(f"warning: could not remove {leftover}: {error}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
