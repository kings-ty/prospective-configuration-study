"""Optional upstream parity check. Run with the pinned checkout on PYTHONPATH."""
import json
import torch
from torch import nn
import predictive_coding as pc
from experiments.nature_cnn_v2.utils import create_model
from pcstudy.learning import ConvNet, train_batch


def compare(rule):
    pc_mode = rule == "pc"
    torch.manual_seed(18)
    conv = {str(i):dict(fn="torch.nn.Conv2d", kwargs=dict(in_channels=cin, out_channels=cout,
            kernel_size=3, stride=2, padding=1, bias=False)) for i,(cin,cout) in enumerate([(3,64),(64,128)])}
    linear = {"hidden":dict(fn="torch.nn.Linear",kwargs=dict(in_features=8192,out_features=512)),
              "last" if pc_mode else "linear_1":dict(fn="torch.nn.Linear",kwargs=dict(in_features=512,out_features=10))}
    official = create_model(pc_mode, "torch.nn.ReLU", "['Weights','PCLayer','Acf']", conv, linear)
    torch.manual_seed(18)
    ours = ConvNet(output_relu=not pc_mode)
    trainer = pc.PCTrainer(official, T=16, update_x_at="all", update_p_at="all",
                           optimizer_x_fn=torch.optim.SGD, optimizer_x_kwargs=dict(lr=.5),
                           optimizer_p_fn=torch.optim.Adam, optimizer_p_kwargs=dict(lr=.0001,weight_decay=.01),
                           x_lr_discount=.5,x_lr_amplifier=1., plot_progress_at=[])
    optimizer = torch.optim.Adam(ours.parameters(), lr=.0001,weight_decay=.01)
    images = torch.rand(3,3,32,32)
    labels = torch.tensor([1,2,3])
    target = nn.functional.one_hot(labels,10).float()
    for _ in range(2):
        official.train()
        trainer.train_on_batch(images, lambda scores: .5*(scores-target).square().sum(),
                               is_log_progress=False, is_return_results_every_t=False,
                               is_checking_after_callback_after_t=False)
        train_batch(ours,optimizer,images,labels,rule,16)
    official.eval()
    diff = float((official(images)-ours(images)).abs().max().detach())
    torch.testing.assert_close(official(images),ours(images),rtol=1e-5,atol=1e-6)
    return diff


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps({rule:compare(rule) for rule in ("bp","pc")}))
