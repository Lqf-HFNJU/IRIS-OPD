"""OPD: query frozen experts at the current student's sampled states."""
import torch

from ..losses import chunked_jsd
from ..teachers import TeacherClient
from ..teachers.understanding import load_teacher_head
from .checkpoint import collect_weights
from .common import TrainingRecord, record_seed
from .rollout import RolloutEngine, materialize_inference_model


class OPD:
    state_source = "current"

    def __init__(self, context):
        self.context = context
        self.behavior_model = None
        self.client = TeacherClient(context.config["teachers"]["endpoints"], rank=context.rank)
        self.teacher_head = (load_teacher_head(context.config["teachers"]["understanding_model"])
                             if "U" in context.datasets else None)

    def _engine(self):
        ctx = self.context
        if self.state_source == "target":
            return RolloutEngine(None, ctx.bundle, ctx.preparer)
        if self.state_source == "current":
            state = collect_weights(ctx.model, rank0_only=False)
            self.behavior_model = materialize_inference_model(
                ctx.config["model"], state=state, existing_model=self.behavior_model,
                device=ctx.device, logits_chunk_size=ctx.config["logits_chunk_size"])
            del state
        elif self.behavior_model is None:
            self.behavior_model = materialize_inference_model(
                ctx.config["model"], checkpoint_path=ctx.config["model"],
                device=ctx.device, logits_chunk_size=ctx.config["logits_chunk_size"])
        else:
            self.behavior_model.to(ctx.device).eval()
        return RolloutEngine(self.behavior_model, ctx.bundle, ctx.preparer)

    def prepare(self, batches, step):
        ctx, result = self.context, {}
        engine = self._engine()
        for task, rows in batches.items():
            result[task] = []
            for position, row in enumerate(rows):
                seed = record_seed(ctx.config["seed"], step, task, position,
                                   ctx.world_size, ctx.rank)
                seeds = row.get("seeds", {})
                arguments = {"seed": seeds.get("rollout", seed),
                             "query_seed": seeds.get("query", seed + 37)}
                if self.state_source == "target":
                    trajectory = engine.from_target(row, **arguments)
                else:
                    trajectory = engine.sample(row, max_new_tokens=row.get(
                        "max_new_tokens", ctx.config["max_response_tokens"]), **arguments)
                count = (len(trajectory.response_ids) if task == "U"
                         else int(trajectory.state.shape[0]))
                result[task].append(TrainingRecord(
                    row, seeds.get("supervision", seed), count, trajectory))
        del engine
        if self.behavior_model is not None:
            self.behavior_model.to("cpu")
            torch.cuda.empty_cache()
        # Collect detached teacher targets before replaying the trainable student.
        for task, items in result.items():
            for item in items:
                trajectory = item.trajectory
                if task == "U":
                    item.teacher = self.client.understanding(
                        item.row, trajectory.response_ids,
                        max_new_tokens=item.row.get("max_new_tokens", ctx.config["max_response_tokens"]))
                else:
                    item.teacher = self.client.image(task, item.row, trajectory.state,
                        trajectory.sigma, image_shape=ctx.preparer.image_shape_for(item.row))
        return result

    def text_loss(self, hidden, head, payload):
        if not payload.get("valid", True):
            return hidden.sum() * 0 + head[:1].sum() * 0
        teacher_hidden = payload["response_hidden"].to(hidden.device, dtype=torch.bfloat16)
        value = chunked_jsd(hidden, teacher_hidden, head, self.teacher_head,
                            chunk_size=self.context.config["logits_chunk_size"])
        return value

    def loss(self, item):
        ctx, trajectory = self.context, item.trajectory
        if item.row["task"] == "U":
            batch = ctx.preparer.prepare_record(item.row, seed=item.seed,
                                                 response_ids=trajectory.response_ids)
            return ctx.model(**batch, objective="distillation",
                             text_distillation_loss=self.text_loss, teacher_target=item.teacher)["loss"]
        batch = ctx.preparer.prepare_record(item.row, seed=item.seed,
                                             flow_state=trajectory.state, flow_sigma=trajectory.sigma)
        return ctx.model(**batch, objective="distillation",
                         teacher_velocity=item.teacher.to(ctx.device, dtype=torch.float32))["loss"]

    def begin_task(self, task):
        if task == "U":
            self.teacher_head = self.teacher_head.to(self.context.device).requires_grad_(False)

    def end_task(self, task):
        if task == "U":
            self.teacher_head = self.teacher_head.cpu()
            torch.cuda.empty_cache()
