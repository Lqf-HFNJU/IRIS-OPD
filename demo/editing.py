"""Edit one or more source images, optionally reasoning about the instruction."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo._common import parser, save, validate_args


def main():
    command = parser(__doc__)
    command.add_argument("--images", nargs="+", required=True)
    command.add_argument("--steps", type=int, default=50)
    command.add_argument("--text-guidance", type=float, default=4.0)
    command.add_argument("--image-guidance", type=float, default=1.5)
    args = command.parse_args()
    validate_args(command, args)
    from iris_opd.inference import BAGELInference

    model = BAGELInference(args.model_path, args.device)
    result = model.edit(
        args.images,
        args.prompt,
        think=args.think,
        seed=args.seed,
        num_timesteps=args.steps,
        cfg_text_scale=args.text_guidance,
        cfg_img_scale=args.image_guidance,
        max_new_tokens=args.max_new_tokens,
    )
    save(result, args.output)


if __name__ == "__main__":
    main()
