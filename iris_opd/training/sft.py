"""SFT: response-token cross entropy and image flow matching."""
from .common import TrainingRecord, record_seed


class SFT:
    def __init__(self, context):
        self.context = context

    def prepare(self, batches, step):
        ctx, prepared = self.context, {}
        for task, rows in batches.items():
            prepared[task] = []
            for position, row in enumerate(rows):
                seed = record_seed(ctx.config["seed"], step, task, position,
                                   ctx.world_size, ctx.rank)
                seed = row.get("seeds", {}).get("supervision", seed)
                count = (len(ctx.preparer.supervised_u_target(row)[1]) if task == "U"
                         else ctx.preparer.packed_latent_shape_for(row)[0])
                prepared[task].append(TrainingRecord(row, seed, count))
        return prepared

    def loss(self, item):
        batch = self.context.preparer.prepare_record(item.row, seed=item.seed)
        return self.context.model(**batch, objective="supervised")["loss"]

    def begin_task(self, task):
        pass

    def end_task(self, task):
        pass
