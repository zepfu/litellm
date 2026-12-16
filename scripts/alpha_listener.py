"""Keep alpha's listening socket open across Watchfiles child reloads."""

import argparse
import os
import socket

from watchfiles import run_process

ALPHA_LISTENER_FD_ENV = "AAWM_ALPHA_LISTENER_FD"
ALPHA_WATCH_PATHS = (
    "/app/litellm",
    "/app/enterprise",
    "/app/litellm-alpha-config.yaml",
    "/app/model_prices_and_context_window.json",
    "/app/context-replacement",
)


def run_alpha_proxy(listener: socket.socket, cli_args: list[str]) -> None:
    """Detach the child's socket and start the ordinary LiteLLM CLI."""
    fd = listener.detach()
    os.set_inheritable(fd, True)
    os.environ[ALPHA_LISTENER_FD_ENV] = str(fd)

    from litellm import run_server

    run_server.main(args=cli_args, standalone_mode=False)


def main(argv: list[str] | None = None) -> int:
    """Own the listener in the supervisor and reload the LiteLLM CLI child."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=4011)
    parser.add_argument("--sigint-timeout", type=int, default=65)
    parser.add_argument("--config", default="/app/litellm-alpha-config.yaml")
    args = parser.parse_args(argv)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((args.host, args.port))
        listener.listen()
        os.environ["AAWM_LITELLM_ENVIRONMENT"] = "litellm-alpha"
        run_process(
            *ALPHA_WATCH_PATHS,
            target=run_alpha_proxy,
            args=(
                listener,
                [
                    "--config",
                    args.config,
                    "--port",
                    str(args.port),
                    "--run_hypercorn",
                ],
            ),
            target_type="function",
            sigint_timeout=args.sigint_timeout,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
