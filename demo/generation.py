"""Generate an image from text, optionally planning with reasoning first."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo._common import parser, save, validate_args


def main():
    command = parser(__doc__)
    command.add_argument("--resolution", type=int, default=1024)
    command.add_argument("--steps", type=int, default=50)
    command.add_argument("--guidance", type=float, default=4.0)
    args = command.parse_args()
    validate_args(command, args)
    from iris_opd.inference import BAGELInference

    model = BAGELInference(args.model_path, args.device)
    result = model.generate(
        args.prompt,
        think=args.think,
        seed=args.seed,
        resolution=args.resolution,
        num_timesteps=args.steps,
        cfg_scale=args.guidance,
        max_new_tokens=args.max_new_tokens,
    )
    save(result, args.output)


if __name__ == "__main__":
    main()
