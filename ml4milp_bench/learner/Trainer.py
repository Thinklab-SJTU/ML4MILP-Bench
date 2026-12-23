from ml4co_kit.learning.train import Trainer as _KitTrainer, Logger, Checkpoint
from pytorch_lightning.utilities import rank_zero_info


class Trainer(_KitTrainer):
    """
    ML4MILP wrapper around ml4co_kit Trainer.

    ml4co_kit currently calls ``model.load_from_checkpoint(ckpt_path)`` on an
    instance inside ``__init__``, which fails for Lightning modules.  Keep the
    public script interface unchanged, but pass the checkpoint to
    ``fit(..., ckpt_path=...)`` where Lightning expects it for resume training.
    """

    def __init__(self, *args, ckpt_path=None, **kwargs):
        self.resume_ckpt_path = ckpt_path
        super().__init__(*args, ckpt_path=None, **kwargs)

    def model_train(self):
        rank_zero_info(
            f"Logging to {self.logger.save_dir}/{self.logger.name}/{self.logger.version}"
        )
        rank_zero_info(f"checkpoint_callback's dirpath is {self.ckpt_save_path}")
        rank_zero_info(f"{'-' * 100}\n" f"{str(self.train_model)}\n" f"{'-' * 100}\n")
        self.fit(self.train_model, ckpt_path=self.resume_ckpt_path)
        self.logger.finalize("success")

__all__ = ["Trainer", "Logger", "Checkpoint"]
