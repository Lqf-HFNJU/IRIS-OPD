"""Answer a question about one or more images, optionally with reasoning."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo._common import parser, save, validate_args


def main():
    command = parser(__doc__)
    command.add_argument("--images", nargs="+", required=True)
    args = command.parse_args()
    validate_args(command, args)
    from iris_opd.inference import BAGELInference

    model = BAGELInference(args.model_path, args.device, understanding_only=True)
    result = model.understand(
        args.images,
        args.prompt,
        think=args.think,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
    )
    save(result, args.output)


if __name__ == "__main__":
    main()
