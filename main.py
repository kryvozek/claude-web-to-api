"""Terminal chat app for Claude.ai using Firefox cookies.txt."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from claude_client import ClaudeAPIError, ClaudeWebClient, EFFORT_LEVELS
from cookies_loader import CookieLoadError, load_claude_cookies

console = Console()
VALID_EFFORTS = [level for level, _desc in EFFORT_LEVELS]


def pick_model(
    models: list[tuple[str, str]],
    current_model: str | None = None,
    fetched_live: bool = True,
) -> str:
    """Display an interactive model picker and return the chosen model ID."""
    title = (
        "Select a Claude Model (autofetched)"
        if fetched_live
        else "Select a Claude Model (fallback list)"
    )
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("#", style="bold yellow", width=4)
    table.add_column("Name", style="bold white")
    table.add_column("Model ID", style="dim")

    for idx, (label, model_id) in enumerate(models, start=1):
        marker = " (current)" if model_id == current_model else ""
        table.add_row(str(idx), f"{label}{marker}", model_id)

    custom_idx = len(models) + 1
    table.add_row(str(custom_idx), "Custom model ID", "Enter any Claude model slug")

    console.print()
    console.print(table)

    valid_choices = [str(i) for i in range(1, custom_idx + 1)]
    choice = Prompt.ask("Choose a model", choices=valid_choices, default="1")
    choice_num = int(choice)

    if choice_num == custom_idx:
        while True:
            custom_id = Prompt.ask("Enter custom model ID").strip()
            if custom_id:
                return custom_id
            console.print("[red]Model ID cannot be empty.[/red]")

    return models[choice_num - 1][1]


def pick_effort(current_effort: str = "default") -> str:
    """Display an interactive effort picker and return the chosen effort level."""
    table = Table(title="Select Effort Level", show_header=True, header_style="bold cyan")
    table.add_column("#", style="bold yellow", width=4)
    table.add_column("Effort", style="bold white")
    table.add_column("Description", style="dim")

    default_choice = "1"
    for idx, (level, desc) in enumerate(EFFORT_LEVELS, start=1):
        marker = " (current)" if level == current_effort else ""
        if level == current_effort:
            default_choice = str(idx)
        table.add_row(str(idx), f"{level}{marker}", desc)

    console.print()
    console.print(table)

    valid_choices = [str(i) for i in range(1, len(EFFORT_LEVELS) + 1)]
    choice = Prompt.ask("Choose effort", choices=valid_choices, default=default_choice)
    return EFFORT_LEVELS[int(choice) - 1][0]


def print_help() -> None:
    console.print(
        Panel(
            "[bold]/model[/bold]           — Switch model (starts a new chat)\n"
            "[bold]/effort [level][/bold]  — Switch effort (default, low, medium, high, max)\n"
            "[bold]/new[/bold]             — Start a new conversation\n"
            "[bold]/help[/bold]            — Show this help message\n"
            "[bold]/exit[/bold]            — Quit the app",
            title="Commands",
            border_style="blue",
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Chat with Claude.ai in your terminal using cookies.txt"
    )
    parser.add_argument(
        "--cookies",
        default="cookies.txt",
        help="Path to Netscape cookies.txt file (default: cookies.txt)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Skip the model picker and use this model ID directly",
    )
    parser.add_argument(
        "--effort",
        choices=VALID_EFFORTS,
        default=None,
        help="Set effort level directly (default, low, medium, high, max)",
    )
    args = parser.parse_args()

    console.print(
        Panel.fit(
            "[bold cyan]Claude Web Terminal[/bold cyan]\n"
            "[dim]Uses your Firefox cookies.txt to chat with claude.ai[/dim]",
            border_style="cyan",
        )
    )

    try:
        cookies = load_claude_cookies(Path(args.cookies))
    except CookieLoadError as exc:
        console.print(f"[bold red]Cookie error:[/bold red] {exc}")
        return 1

    console.print(f"[green]Loaded {len(cookies)} claude.ai cookies from {args.cookies}.[/green]")

    client = ClaudeWebClient(cookies)
    with console.status("[cyan]Connecting to claude.ai...[/cyan]"):
        try:
            _org_id, org_name = client.connect()
        except Exception as exc:
            console.print(f"[bold red]Connection failed:[/bold red] {exc}")
            return 1

    console.print(f"[green]Connected as:[/green] [bold]{org_name}[/bold]")

    with console.status("[cyan]Fetching available models...[/cyan]"):
        models, fetched_live = client.fetch_models()

    if fetched_live:
        console.print(f"[green]Autofetched {len(models)} models from claude.ai.[/green]")
    else:
        console.print(
            "[yellow]Could not autofetch models from claude.ai; using fallback list.[/yellow]"
        )

    model = args.model or pick_model(models, fetched_live=fetched_live)
    effort = args.effort or pick_effort("default")

    console.print(
        f"[cyan]Active model:[/cyan] [bold]{model}[/bold]  |  "
        f"[cyan]Effort:[/cyan] [bold]{effort}[/bold]"
    )
    print_help()

    conversation_id: str | None = None

    while True:
        try:
            user_input = console.input("\n[bold green]You>[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in ("/exit", "/quit"):
            console.print("[dim]Goodbye![/dim]")
            break
        if cmd == "/help":
            print_help()
            continue
        if cmd == "/new":
            conversation_id = None
            console.print("[yellow]Started a fresh conversation.[/yellow]")
            continue
        if cmd == "/model":
            model = pick_model(models, current_model=model, fetched_live=fetched_live)
            conversation_id = None
            console.print(
                f"[cyan]Switched model to:[/cyan] [bold]{model}[/bold] (new conversation)"
            )
            continue
        if cmd == "/effort" or cmd.startswith("/effort "):
            parts = cmd.split(maxsplit=1)
            if len(parts) == 2 and parts[1] in VALID_EFFORTS:
                effort = parts[1]
            else:
                if len(parts) == 2:
                    console.print(
                        f"[yellow]Unknown effort '{parts[1]}'. Choose from: {', '.join(VALID_EFFORTS)}[/yellow]"
                    )
                effort = pick_effort(current_effort=effort)
            console.print(f"[cyan]Effort set to:[/cyan] [bold]{effort}[/bold]")
            continue

        try:
            if conversation_id is None:
                with console.status("[cyan]Creating conversation...[/cyan]"):
                    conversation_id = client.create_conversation(model=model)

            got_output = False
            in_thinking = False
            printed_answer_header = False

            for kind, chunk in client.send_message(
                conversation_id, user_input, model=model, effort=effort
            ):
                got_output = True
                if kind == "thinking":
                    if not in_thinking:
                        console.print("\n[dim italic]Thinking:[/dim italic] ", end="")
                        in_thinking = True
                    console.print(chunk, end="", style="dim italic", markup=False, highlight=False)
                else:
                    if not printed_answer_header:
                        prefix = "\n\n" if in_thinking else "\n"
                        console.print(f"{prefix}[bold magenta]Claude>[/bold magenta] ", end="")
                        printed_answer_header = True
                    console.print(chunk, end="", markup=False, highlight=False)
                sys.stdout.flush()

            if not got_output:
                console.print("\n[dim](No text returned)[/dim]")
            else:
                console.print()
        except ClaudeAPIError as exc:
            console.print(f"\n[bold red]API Error:[/bold red] {exc}")
        except KeyboardInterrupt:
            console.print("\n[yellow]Response interrupted.[/yellow]")
        except Exception as exc:
            console.print(f"\n[bold red]Unexpected error:[/bold red] {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
