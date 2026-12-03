"""Choose which model version the app scores in shadow mode.

    python -m ml.challenger set 1 --model-name velib-forecaster
    python -m ml.challenger clear --model-name velib-forecaster

The challenger sees the same requests and the same live snapshots as the champion. Its answers
are logged and measured but never returned to a user. Reload the app afterwards.
"""

from __future__ import annotations

import argparse
import sys

from ml.registry import Registry, RegistryError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["set", "clear", "show"])
    parser.add_argument("version", nargs="?")
    parser.add_argument("--model-name", default="velib-forecaster")
    args = parser.parse_args()
    registry = Registry(args.model_name)
    try:
        if args.action == "set":
            if not args.version:
                parser.error("set needs a version")
            registry.set_challenger(args.version)
        elif args.action == "clear":
            registry.clear_challenger()
    except RegistryError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 1
    champion, challenger = registry.champion(), registry.challenger()
    print(
        f"{args.model_name}: champion version {champion.version if champion else 'none'}, "
        f"challenger version {challenger.version if challenger else 'none'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
