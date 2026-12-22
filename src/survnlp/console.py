"""Terminal output for the project's command-line tools.

Uses `rich` (coloured stages, tables, progress bars) when it is installed and
falls back to plain text, so every script still runs on a bare environment.
"""
from __future__ import annotations

import sys
import time
from contextlib import contextmanager

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
    from rich.table import Table
    from rich.theme import Theme
    RICH = True
except ImportError:  # pragma: no cover - plain fallback
    RICH = False

THEME = {"stage": "bold #e8c46a", "dim": "grey58", "ok": "bold green", "warn": "bold yellow", "fail": "bold red",
         "key": "#9ec3ff", "title": "bold white on #12305A"}
con = Console(theme=Theme(THEME), highlight=True, soft_wrap=False) if RICH else None


def out(*parts, style=None):
    """Print one line; numbers, shapes and paths are highlighted automatically."""
    text = " ".join(str(p) for p in parts)
    if RICH:
        con.print(text, markup=False, style=style)
    else:
        print(text)


def banner(title: str, subtitle: str = ""):
    if RICH:
        con.print(Panel.fit(f"[bold]{title}[/]" + (f"\n[dim]{subtitle}[/]" if subtitle else ""),
                            border_style="#B38A2E", padding=(0, 2)))
    else:
        print("=" * 78 + f"\n{title}\n{subtitle}\n" + "=" * 78)


def stage(n: int | str, total: int | None, title: str):
    label = f"Step {n} of {total}" if total else f"{n}"
    if RICH:
        con.print()
        con.rule(f"[stage]{label}[/]  [bold]{title}[/]", align="left", style="#33496b")
    else:
        print("\n" + "=" * 78 + f"\n{label}  {title}\n" + "=" * 78)


def kv(rows, key_width: int = 22):
    """Aligned key/value lines."""
    if RICH:
        t = Table.grid(padding=(0, 2))
        t.add_column(style="key", no_wrap=True, min_width=key_width)
        t.add_column()
        for k, v in rows:
            t.add_row(str(k), str(v))
        con.print(t)
    else:
        for k, v in rows:
            print(f"{str(k):<{key_width}} {v}")


def table(columns, rows, title: str | None = None):
    if RICH:
        t = Table(title=title, title_justify="left", header_style="bold", border_style="#33496b", show_lines=False)
        for c in columns:
            if isinstance(c, tuple):
                t.add_column(c[0], justify=c[1])
            else:
                t.add_column(c)
        for r in rows:
            t.add_row(*[str(x) for x in r])
        con.print(t)
    else:
        if title:
            print(title)
        names = [c[0] if isinstance(c, tuple) else c for c in columns]
        print(" | ".join(names))
        for r in rows:
            print(" | ".join(str(x) for x in r))


def status(level: str, text: str):
    tag = {"ok": "PASS", "done": "DONE", "warn": "WARN", "fail": "FAIL", "info": "INFO"}[level]
    if RICH:
        style = {"ok": "ok", "done": "ok", "warn": "warn", "fail": "fail", "info": "key"}[level]
        con.print(f"[{style}]{tag}[/]  {text}", highlight=False)
    else:
        print(f"{tag}  {text}")


def badge(level: str) -> str:
    tag = {"ok": "PASS", "warn": "WARN", "fail": "FAIL"}[level]
    return f"[{level}]{tag}[/]" if RICH else tag


@contextmanager
def spinner(text: str):
    t0 = time.time()
    if RICH:
        with con.status(f"[dim]{text}[/]", spinner="dots"):
            yield
        con.print(f"[ok]done[/] {text} [dim]({time.time() - t0:.1f} s)[/]", highlight=False)
    else:
        print(text + " ...", end="", flush=True)
        yield
        print(f" done ({time.time() - t0:.1f} s)")


def progress(total: int, text: str):
    """Context manager yielding an advance() function."""
    if RICH:
        p = Progress(SpinnerColumn(), TextColumn("[bold]{task.description}"), BarColumn(bar_width=None),
                     MofNCompleteColumn(), TimeElapsedColumn(), console=con, transient=False)
        task = p.add_task(text, total=total)

        @contextmanager
        def ctx():
            with p:
                yield lambda n=1: p.advance(task, n)
        return ctx()

    @contextmanager
    def plain():
        k = [0]

        def adv(n=1):
            k[0] += n
            print(f"\r{text}: {k[0]}/{total}", end="", flush=True)
        yield adv
        print()
    return plain()


def isatty() -> bool:
    return sys.stdout.isatty()
