#!/usr/bin/env python3
"""Make the cloud and review fallback chains Synthetic -> DeepInfra -> CPU.

Edits brainrouter YAML files in place (comments kept; idempotent):
- appends `cloud/cpu/<model>` as the last member of `review.fallback_chain`
  and `cloud.fallback_chain`;
- sets `review.allow_local_fallback` and `cloud.local_fallback` to false, so
  neither chain falls through to the resident (Crucible) engine any more.
  Seat traffic on the `local` model still fails over to the cloud chain.
Usage: apply_brainrouter_config.py <cpu-model-id> <yaml>...
"""
import re, sys

NOTE = ("  # {date}: Jerome - chat and review fall through Synthetic -> DeepInfra ->\n"
        "  # the on-demand CPU engine (cloud/cpu, ik_llama.cpp); Crucible is not in\n"
        "  # this chain. Revert: ~/.local/bin/brainrouter-config-rollback.sh\n")


def section(lines, name):
    start = next(i for i, l in enumerate(lines) if l.rstrip() == f"{name}:")
    end = next((i for i in range(start + 1, len(lines)) if lines[i] and not lines[i][0].isspace() and not lines[i].startswith("#")), len(lines))
    return start, end


APPROVED = re.compile(r"^cloud/(deepinfra|cpu)/")


def edit(text, member, date):
    """Raises ValueError if a chain holds anything but DeepInfra and the CPU peer."""
    lines = text.split("\n")
    for name, flag in (("review", "allow_local_fallback"), ("cloud", "local_fallback")):
        start, end = section(lines, name)
        chain = next(i for i in range(start, end) if lines[i].strip() == "fallback_chain:")
        last = chain
        while last + 1 < end and re.match(r"^\s+- ", lines[last + 1]):
            last += 1
        stray = [lines[i].strip()[2:] for i in range(chain + 1, last + 1) if not APPROVED.match(lines[i].strip()[2:])]
        if stray:
            raise ValueError(f"{name}.fallback_chain has members outside Synthetic -> DeepInfra -> CPU: {stray}")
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
    return "\n".join(lines)


if __name__ == "__main__":
    import datetime
    member = f"cloud/cpu/{sys.argv[1]}"
    for path in sys.argv[2:]:
        text = open(path).read()
        try:
            new = edit(text, member, datetime.date.today().isoformat())
        except ValueError as error:
            sys.exit(f"{path}: {error}; nothing changed")
        if new != text:
            open(path, "w").write(new)
            print(f"updated {path}")
        else:
            print(f"unchanged {path}")
