# Bundled model sources

`bagel/` contains model, tokenizer, autoencoder, and image-transform sources from
[BAGEL](https://github.com/ByteDance-Seed/Bagel), used by the demos and evaluation
inference. Its image-transform configuration is also used during training.
`unirl/` contains the BAGEL model implementation and rollout prefill/velocity
helpers from [UniRL](https://github.com/Tencent-Hunyuan/UniRL), used by training
and student rollouts.

Both trees contain only the required source subsets. Local changes trim unused
package exports, configuration sections, data utilities, and rollout helpers;
the unused optional attention fallback is removed from the UniRL subset.
Both source trees retain their upstream licenses and copyright notices.
Model weights are loaded from the paths supplied to the training and inference
commands.

## License notices

Bundled third-party sources retain their own terms. The project's Apache-2.0
license does not replace the source-specific notices below.

| Bundled source | Upstream source | Retained license text |
| :------------- | :-------------- | :-------------------- |
| `bagel/` root license | [BAGEL](https://github.com/ByteDance-Seed/Bagel) | [Apache-2.0](bagel/LICENSE) |
| `unirl/` root license | [UniRL](https://github.com/Tencent-Hunyuan/UniRL) | [Apache-2.0](unirl/LICENSE) |
| DiT-derived [BAGEL helper](bagel/modeling/bagel/modeling_utils.py) and [UniRL helper](unirl/unirl/models/bagel/vendor/modeling/bagel/modeling_utils.py) | [DiT](https://github.com/facebookresearch/DiT) | CC-BY-NC-4.0: [BAGEL copy](bagel/LICENSE-DiT), [UniRL copy](unirl/LICENSE-DiT) |
| TaylorSeer [BAGEL helper](bagel/modeling/cache_utils/taylorseer.py) and [UniRL helper](unirl/unirl/models/bagel/vendor/modeling/cache_utils/taylorseer.py) | [TaylorSeer xDiT sources](https://github.com/Shenyi-Z/TaylorSeer/tree/main/TaylorSeers-xDiT/taylorseer_flux) | Upstream GPL-3.0: [BAGEL copy](bagel/LICENSE-TaylorSeer), [UniRL copy](unirl/LICENSE-TaylorSeer) |

The DiT-derived helpers retain the Facebook and ByteDance copyright notices and
their explicit CC-BY-NC-4.0 declarations. The TaylorSeer helpers retain their
`Adapted from`, `Copied from` and `Modified from` references; the accompanying
GPL-3.0 texts preserve the license of those cited upstream sources. We thank the
DiT and TaylorSeer authors for their contributions.
