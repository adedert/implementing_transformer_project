import torch.optim as optim

class TransformerScheduler:
    def __init__(self, optimizer, d_model, warmup_steps):
        """
        Custom scheduler for Transformer training.
        """
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.current_step = 0

    def step(self):
        """Updates the learning rate of the optimizer."""
        self.current_step += 1
        lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def get_lr(self):
        """Calculates the current learning rate."""
        return (self.d_model ** -0.5) * min(
            self.current_step ** -0.5, 
            self.current_step * (self.warmup_steps ** -1.5)
        )
    
def get_adamw_optimizer(model, lr=3e-4, weight_decay=0.01):
    no_decay = ["bias", "layer_norm", "LayerNorm", "embedding", "embeddings"]

    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters()
                       if not any(nd in n for nd in no_decay)],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters()
                       if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]

    return optim.AdamW(
        optimizer_grouped_parameters,
        lr=lr,
        betas=(0.9, 0.98),   # common for Transformers
        eps=1e-9,
    )